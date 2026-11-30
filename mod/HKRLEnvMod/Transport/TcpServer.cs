using System;
using System.Collections.Concurrent;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;

namespace HKRLEnvMod.Transport
{
    public readonly struct QueuedFrame
    {
        public QueuedFrame(long sessionId, byte[] payload)
        {
            SessionId = sessionId;
            Payload = payload;
        }

        public long SessionId { get; }
        public byte[] Payload { get; }
    }

    /// <summary>
    /// TCP environment server (docs/protocol.md). Runs the accept/recv/send loop on
    /// a DEDICATED NETWORK THREAD. It only marshals length-prefixed FlatBuffers
    /// frames between the socket and thread-safe queues — it NEVER touches Unity
    /// objects (docs/mod_dev.md §5). Bind to localhost/LAN only (PRD §9.10).
    /// </summary>
    public sealed class TcpServer : IDisposable
    {
        private const int MaxFrameBytes = 16 * 1024 * 1024;
        private static readonly byte[] AuthPrefix = Encoding.ASCII.GetBytes("HKRL_AUTH\0");

        private readonly IPAddress _address;
        private readonly int _port;
        private readonly string? _authToken;
        private readonly object _gate = new();

        private TcpListener? _listener;
        private volatile TcpClient? _client;
        private Thread? _thread;
        private volatile bool _running;
        private long _sessionId;

        /// <summary>Inbound StepRequest frames, drained by the main thread.</summary>
        public readonly ConcurrentQueue<QueuedFrame> InboundRequests = new();

        /// <summary>Outbound StepResponse frames, filled by the main thread.</summary>
        public readonly ConcurrentQueue<QueuedFrame> OutboundResponses = new();

        public TcpServer(string host = "127.0.0.1", int port = 5555, string? authToken = null)
        {
            if (authToken == string.Empty)
            {
                throw new ArgumentException("authToken must not be empty", nameof(authToken));
            }
            if (port < 1 || port > 65535)
            {
                throw new ArgumentOutOfRangeException(nameof(port), "port must be in [1, 65535]");
            }

            _address = ResolveAddress(host);
            if (IPAddress.Any.Equals(_address) || IPAddress.IPv6Any.Equals(_address))
            {
                throw new ArgumentException(
                    "wildcard binds are forbidden; use loopback or an explicit LAN address",
                    nameof(host));
            }
            if (!IPAddress.IsLoopback(_address) && authToken == null)
            {
                throw new ArgumentException(
                    "authToken is required for non-loopback listeners",
                    nameof(authToken));
            }
            _port = port;
            _authToken = authToken;
        }

        /// <summary>Start the network thread (accept + recv/send loop).</summary>
        public void Start()
        {
            lock (_gate)
            {
                if (_running)
                {
                    return;
                }

                _running = true;
                _listener = new TcpListener(_address, _port);
                _listener.Start();
                _thread = new Thread(Run)
                {
                    IsBackground = true,
                    Name = "HKRL TcpServer"
                };
                _thread.Start();
            }
        }

        public void Dispose()
        {
            lock (_gate)
            {
                if (!_running)
                {
                    return;
                }

                _running = false;
                CloseClient();
                _listener?.Stop();
                _listener = null;
            }

            if (_thread != null && _thread.IsAlive)
            {
                _thread.Join(millisecondsTimeout: 500);
            }
            _thread = null;
        }

        private void Run()
        {
            while (_running)
            {
                try
                {
                    var listener = _listener;
                    if (listener == null)
                    {
                        return;
                    }

                    using var client = listener.AcceptTcpClient();
                    ConfigureClient(client);
                    ClearConnectionQueues();
                    var sessionId = Interlocked.Increment(ref _sessionId);
                    _client = client;
                    ServeClient(client, sessionId);
                }
                catch (SocketException)
                {
                    if (_running)
                    {
                        CloseClient();
                    }
                }
                catch (ObjectDisposedException)
                {
                    return;
                }
                catch (IOException)
                {
                    CloseClient();
                }
                finally
                {
                    CloseClient();
                }
            }
        }

        public long CurrentSessionId => Interlocked.Read(ref _sessionId);

        public bool HasClient => _client != null;

        public bool IsCurrentSession(long sessionId)
        {
            return sessionId == CurrentSessionId && HasClient;
        }

        public void EnqueueResponse(long sessionId, byte[] frame)
        {
            OutboundResponses.Enqueue(new QueuedFrame(sessionId, frame));
        }

        private void ServeClient(TcpClient client, long sessionId)
        {
            using var stream = client.GetStream();
            var authenticated = _authToken == null;

            while (_running && client.Connected)
            {
                if (IsClientDisconnected(client))
                {
                    return;
                }

                if (authenticated)
                {
                    DrainOutbound(stream, sessionId);
                }

                if (!stream.DataAvailable)
                {
                    Thread.Sleep(1);
                    continue;
                }

                var payload = ReadFrame(stream);
                if (payload == null)
                {
                    return;
                }

                if (IsAuthFrame(payload))
                {
                    authenticated = ValidateAuthFrame(payload);
                    if (!authenticated)
                    {
                        return;
                    }
                    continue;
                }

                if (!authenticated)
                {
                    return;
                }

                InboundRequests.Enqueue(new QueuedFrame(sessionId, payload));
            }
        }

        private static bool IsClientDisconnected(TcpClient client)
        {
            try
            {
                var socket = client.Client;
                return socket.Poll(0, SelectMode.SelectRead) && socket.Available == 0;
            }
            catch (SocketException)
            {
                return true;
            }
            catch (ObjectDisposedException)
            {
                return true;
            }
        }

        private void DrainOutbound(NetworkStream stream, long sessionId)
        {
            while (_running && OutboundResponses.TryDequeue(out var frame))
            {
                if (frame.SessionId != sessionId)
                {
                    continue;
                }

                stream.Write(frame.Payload, 0, frame.Payload.Length);
            }
        }

        private static byte[]? ReadFrame(NetworkStream stream)
        {
            var header = new byte[sizeof(int)];
            if (!ReadExact(stream, header, header.Length))
            {
                return null;
            }

            if (!BitConverter.IsLittleEndian)
            {
                Array.Reverse(header);
            }

            var length = BitConverter.ToInt32(header, 0);
            if (length <= 0 || length > MaxFrameBytes)
            {
                throw new IOException($"invalid frame length: {length}");
            }

            var payload = new byte[length];
            return ReadExact(stream, payload, payload.Length) ? payload : null;
        }

        private bool ValidateAuthFrame(byte[] payload)
        {
            if (_authToken == null)
            {
                return true;
            }

            byte[] expected = Encoding.UTF8.GetBytes(_authToken);
            int suppliedLength = payload.Length - AuthPrefix.Length;
            int difference = suppliedLength ^ expected.Length;
            int compareLength = Math.Max(suppliedLength, expected.Length);
            for (var i = 0; i < compareLength; i++)
            {
                byte supplied = i < suppliedLength
                    ? payload[AuthPrefix.Length + i]
                    : (byte)0;
                byte wanted = i < expected.Length ? expected[i] : (byte)0;
                difference |= supplied ^ wanted;
            }

            return difference == 0;
        }

        private static bool IsAuthFrame(byte[] payload)
        {
            if (payload.Length < AuthPrefix.Length)
            {
                return false;
            }

            for (var i = 0; i < AuthPrefix.Length; i++)
            {
                if (payload[i] != AuthPrefix[i])
                {
                    return false;
                }
            }

            return true;
        }

        private static bool ReadExact(Stream stream, byte[] buffer, int length)
        {
            var offset = 0;
            while (offset < length)
            {
                var read = stream.Read(buffer, offset, length - offset);
                if (read == 0)
                {
                    return false;
                }

                offset += read;
            }

            return true;
        }

        private void CloseClient()
        {
            var client = _client;
            _client = null;
            ClearConnectionQueues();
            client?.Close();
        }

        private void ClearConnectionQueues()
        {
            while (InboundRequests.TryDequeue(out _))
            {
            }
            while (OutboundResponses.TryDequeue(out _))
            {
            }
        }

        private static void ConfigureClient(TcpClient client)
        {
            client.NoDelay = true;
            client.ReceiveTimeout = 1000;
            client.SendTimeout = 1000;
        }

        private static IPAddress ResolveAddress(string host)
        {
            if (string.IsNullOrWhiteSpace(host))
            {
                throw new ArgumentException("host must not be empty", nameof(host));
            }
            if (string.Equals(host, "localhost", StringComparison.OrdinalIgnoreCase))
            {
                return IPAddress.Loopback;
            }

            return IPAddress.Parse(host);
        }
    }
}

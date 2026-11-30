using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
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
        private const int MaxRequestFrameBytes = 64 * 1024;
        private const int MaxResponseFrameBytes = 1 * 1024 * 1024;
        private const int MaxPendingInboundFrames = 8;
        private const int MaxPendingInboundBytes = MaxPendingInboundFrames * MaxRequestFrameBytes;
        private const int MaxPendingOutboundFrames = 8;
        private const int MaxPendingOutboundBytes = MaxResponseFrameBytes + sizeof(int);
        private const int MaxOutboundFramesPerPass = 4;
        private const int AuthenticationTimeoutMilliseconds = 5_000;
        private const int ClientIdleTimeoutMilliseconds = 30_000;
        private const int FrameTimeoutMilliseconds = 5_000;
        private const int AuthNonceBytes = 32;
        private const int AuthProofBytes = 32;
        private static readonly byte[] AuthInitPrefix = Encoding.ASCII.GetBytes("HKRL_AUTH_INIT\0");
        private static readonly byte[] AuthChallengePrefix = Encoding.ASCII.GetBytes("HKRL_AUTH_CHALLENGE\0");
        private static readonly byte[] AuthResponsePrefix = Encoding.ASCII.GetBytes("HKRL_AUTH_RESPONSE\0");
        private static readonly byte[] ServerProofLabel = Encoding.ASCII.GetBytes("HKRL_SERVER_PROOF\0");
        private static readonly byte[] ClientProofLabel = Encoding.ASCII.GetBytes("HKRL_CLIENT_PROOF\0");

        private readonly IPAddress _address;
        private readonly int _port;
        private readonly string? _authToken;
        private readonly object _gate = new();
        private readonly object _queueGate = new();
        private readonly Queue<QueuedFrame> _inboundRequests = new();
        private readonly Queue<QueuedFrame> _outboundResponses = new();

        private TcpListener? _listener;
        private volatile TcpClient? _client;
        private Thread? _thread;
        private volatile bool _running;
        private long _sessionId;
        private int _pendingInboundBytes;
        private int _pendingOutboundBytes;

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
                    ServeClient(client);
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
                    if (!_running)
                    {
                        return;
                    }
                    CloseClient();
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
            if (!IsCurrentSession(sessionId))
            {
                return;
            }

            if (!TryEnqueueOutbound(new QueuedFrame(sessionId, frame)))
            {
                DisconnectClient(sessionId);
            }
        }

        internal bool TryPeekRequest(out QueuedFrame frame)
        {
            lock (_queueGate)
            {
                if (_inboundRequests.Count == 0)
                {
                    frame = default;
                    return false;
                }

                frame = _inboundRequests.Peek();
                return true;
            }
        }

        internal bool TryDequeueRequest(out QueuedFrame frame)
        {
            lock (_queueGate)
            {
                if (_inboundRequests.Count == 0)
                {
                    frame = default;
                    return false;
                }

                frame = _inboundRequests.Dequeue();
                _pendingInboundBytes -= frame.Payload.Length;
                return true;
            }
        }

        internal void DisconnectSession(long sessionId)
        {
            DisconnectClient(sessionId);
        }

        private void ServeClient(TcpClient client)
        {
            using var stream = client.GetStream();
            if (!AuthenticateClient(client, stream)
                || !_running
                || IsClientDisconnected(client))
            {
                return;
            }

            long sessionId;
            lock (_gate)
            {
                if (!_running)
                {
                    return;
                }

                ClearConnectionQueues();
                sessionId = Interlocked.Increment(ref _sessionId);
                _client = client;
            }

            var authenticated = true;
            var idleDeadline = DeadlineAfter(ClientIdleTimeoutMilliseconds);

            while (_running && client.Connected)
            {
                if (IsDeadlineExpired(idleDeadline) || IsClientDisconnected(client))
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

                var payload = ReadFrame(client, stream, DeadlineAfter(FrameTimeoutMilliseconds));
                if (payload == null)
                {
                    return;
                }
                idleDeadline = DeadlineAfter(ClientIdleTimeoutMilliseconds);

                if (IsAuthFrame(payload))
                {
                    if (authenticated)
                    {
                        return;
                    }
                }

                if (!TryEnqueueInbound(new QueuedFrame(sessionId, payload)))
                {
                    return;
                }
            }
        }

        private bool AuthenticateClient(TcpClient client, NetworkStream stream)
        {
            if (_authToken == null)
            {
                return true;
            }

            var initPayload = ReadFrame(
                client,
                stream,
                DeadlineAfter(AuthenticationTimeoutMilliseconds));
            if (initPayload == null
                || !TryReadAuthValue(initPayload, AuthInitPrefix, AuthNonceBytes, out byte[] clientNonce))
            {
                return false;
            }

            byte[] serverNonce = CreateNonce();
            byte[] serverProof = ComputeAuthProof(
                _authToken,
                ServerProofLabel,
                clientNonce,
                serverNonce);
            WriteFrame(stream, JoinAuthFrame(AuthChallengePrefix, serverNonce, serverProof));

            var responsePayload = ReadFrame(
                client,
                stream,
                DeadlineAfter(AuthenticationTimeoutMilliseconds));
            if (responsePayload == null
                || !TryReadAuthValue(
                    responsePayload,
                    AuthResponsePrefix,
                    AuthProofBytes,
                    out byte[] suppliedProof))
            {
                return false;
            }

            byte[] expectedProof = ComputeAuthProof(
                _authToken,
                ClientProofLabel,
                clientNonce,
                serverNonce);
            return FixedTimeEquals(suppliedProof, expectedProof);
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
            for (var sent = 0;
                sent < MaxOutboundFramesPerPass
                    && _running
                    && TryDequeueOutbound(out var frame);
                sent++)
            {
                if (frame.SessionId != sessionId)
                {
                    continue;
                }

                stream.Write(frame.Payload, 0, frame.Payload.Length);
            }
        }

        private byte[]? ReadFrame(TcpClient client, NetworkStream stream, long deadline)
        {
            var header = new byte[sizeof(int)];
            if (!ReadExact(client, stream, header, header.Length, deadline))
            {
                return null;
            }

            if (!BitConverter.IsLittleEndian)
            {
                Array.Reverse(header);
            }

            var length = BitConverter.ToInt32(header, 0);
            if (length <= 0 || length > MaxRequestFrameBytes)
            {
                throw new IOException($"invalid frame length: {length}");
            }

            var payload = new byte[length];
            return ReadExact(client, stream, payload, payload.Length, deadline) ? payload : null;
        }

        private bool TryEnqueueInbound(QueuedFrame frame)
        {
            lock (_queueGate)
            {
                if (_inboundRequests.Count >= MaxPendingInboundFrames
                    || _pendingInboundBytes > MaxPendingInboundBytes - frame.Payload.Length)
                {
                    return false;
                }

                _inboundRequests.Enqueue(frame);
                _pendingInboundBytes += frame.Payload.Length;
                return true;
            }
        }

        private bool TryEnqueueOutbound(QueuedFrame frame)
        {
            var frameBytes = frame.Payload.Length;
            if (frameBytes > MaxResponseFrameBytes + sizeof(int))
            {
                return false;
            }

            lock (_queueGate)
            {
                if (_outboundResponses.Count >= MaxPendingOutboundFrames
                    || _pendingOutboundBytes > MaxPendingOutboundBytes - frameBytes)
                {
                    return false;
                }

                _outboundResponses.Enqueue(frame);
                _pendingOutboundBytes += frameBytes;
                return true;
            }
        }

        private bool TryDequeueOutbound(out QueuedFrame frame)
        {
            lock (_queueGate)
            {
                if (_outboundResponses.Count == 0)
                {
                    frame = default;
                    return false;
                }

                frame = _outboundResponses.Dequeue();
                _pendingOutboundBytes -= frame.Payload.Length;
                return true;
            }
        }

        private static byte[] CreateNonce()
        {
            var nonce = new byte[AuthNonceBytes];
            using (RandomNumberGenerator random = RandomNumberGenerator.Create())
            {
                random.GetBytes(nonce);
            }
            return nonce;
        }

        private static byte[] ComputeAuthProof(
            string authToken,
            byte[] label,
            byte[] clientNonce,
            byte[] serverNonce)
        {
            byte[] key = Encoding.UTF8.GetBytes(authToken);
            var message = new byte[label.Length + clientNonce.Length + serverNonce.Length];
            Buffer.BlockCopy(label, 0, message, 0, label.Length);
            Buffer.BlockCopy(clientNonce, 0, message, label.Length, clientNonce.Length);
            Buffer.BlockCopy(
                serverNonce,
                0,
                message,
                label.Length + clientNonce.Length,
                serverNonce.Length);
            try
            {
                using var hmac = new HMACSHA256(key);
                return hmac.ComputeHash(message);
            }
            finally
            {
                Array.Clear(key, 0, key.Length);
                Array.Clear(message, 0, message.Length);
            }
        }

        private static byte[] JoinAuthFrame(byte[] prefix, byte[] first, byte[] second)
        {
            var payload = new byte[prefix.Length + first.Length + second.Length];
            Buffer.BlockCopy(prefix, 0, payload, 0, prefix.Length);
            Buffer.BlockCopy(first, 0, payload, prefix.Length, first.Length);
            Buffer.BlockCopy(second, 0, payload, prefix.Length + first.Length, second.Length);
            return payload;
        }

        private static bool TryReadAuthValue(
            byte[] payload,
            byte[] prefix,
            int valueLength,
            out byte[] value)
        {
            if (payload.Length != prefix.Length + valueLength || !StartsWith(payload, prefix))
            {
                value = Array.Empty<byte>();
                return false;
            }

            value = new byte[valueLength];
            Buffer.BlockCopy(payload, prefix.Length, value, 0, valueLength);
            return true;
        }

        private static bool IsAuthFrame(byte[] payload)
        {
            return TryReadAuthValue(payload, AuthInitPrefix, AuthNonceBytes, out _)
                || TryReadAuthValue(payload, AuthResponsePrefix, AuthProofBytes, out _);
        }

        private static bool StartsWith(byte[] payload, byte[] prefix)
        {
            if (payload.Length < prefix.Length)
            {
                return false;
            }

            for (var i = 0; i < prefix.Length; i++)
            {
                if (payload[i] != prefix[i])
                {
                    return false;
                }
            }

            return true;
        }

        private static bool FixedTimeEquals(byte[] supplied, byte[] expected)
        {
            int difference = supplied.Length ^ expected.Length;
            int compareLength = Math.Max(supplied.Length, expected.Length);
            for (var i = 0; i < compareLength; i++)
            {
                byte suppliedByte = i < supplied.Length ? supplied[i] : (byte)0;
                byte expectedByte = i < expected.Length ? expected[i] : (byte)0;
                difference |= suppliedByte ^ expectedByte;
            }

            return difference == 0;
        }

        private static void WriteFrame(Stream stream, byte[] payload)
        {
            byte[] header = BitConverter.GetBytes(payload.Length);
            if (!BitConverter.IsLittleEndian)
            {
                Array.Reverse(header);
            }

            stream.Write(header, 0, header.Length);
            stream.Write(payload, 0, payload.Length);
        }

        private bool ReadExact(
            TcpClient client,
            NetworkStream stream,
            byte[] buffer,
            int length,
            long deadline)
        {
            var offset = 0;
            while (_running && offset < length)
            {
                if (IsDeadlineExpired(deadline) || IsClientDisconnected(client))
                {
                    return false;
                }

                if (!stream.DataAvailable)
                {
                    Thread.Sleep(1);
                    continue;
                }

                var read = stream.Read(buffer, offset, length - offset);
                if (read == 0)
                {
                    return false;
                }

                offset += read;
            }

            return offset == length;
        }

        private static long DeadlineAfter(int timeoutMilliseconds)
        {
            return Stopwatch.GetTimestamp()
                + (long)(timeoutMilliseconds * (double)Stopwatch.Frequency / 1000.0);
        }

        private static bool IsDeadlineExpired(long deadline)
        {
            return Stopwatch.GetTimestamp() >= deadline;
        }

        private void CloseClient()
        {
            TcpClient? client;
            lock (_gate)
            {
                client = _client;
                _client = null;
                ClearConnectionQueues();
            }
            client?.Close();
        }

        private void DisconnectClient(long sessionId)
        {
            TcpClient? client;
            lock (_gate)
            {
                client = _client;
                if (client == null || sessionId != CurrentSessionId)
                {
                    return;
                }

                _client = null;
                ClearConnectionQueues();
            }
            client.Close();
        }

        private void ClearConnectionQueues()
        {
            lock (_queueGate)
            {
                _inboundRequests.Clear();
                _outboundResponses.Clear();
                _pendingInboundBytes = 0;
                _pendingOutboundBytes = 0;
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

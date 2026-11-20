"""Minimal OSC 1.0 encoder/decoder and UDP sender (no external dependency).

Only the argument types needed by the bridge are supported:
int32 ('i'), float32 ('f'), string ('s') and blob ('b').
"""

import socket
import struct


def _pad(data):
    return data + b"\x00" * (-len(data) % 4)


def _osc_string(value):
    return _pad(value.encode("utf-8") + b"\x00")


def encode_message(address, *args):
    tags = ","
    payload = b""
    for arg in args:
        if isinstance(arg, bool):
            arg = int(arg)
        if isinstance(arg, int):
            tags += "i"
            payload += struct.pack(">i", arg)
        elif isinstance(arg, float):
            tags += "f"
            payload += struct.pack(">f", arg)
        elif isinstance(arg, str):
            tags += "s"
            payload += _osc_string(arg)
        elif isinstance(arg, (bytes, bytearray)):
            tags += "b"
            payload += struct.pack(">i", len(arg)) + _pad(bytes(arg))
        else:
            raise TypeError(f"Unsupported OSC argument type: {type(arg).__name__}")
    return _osc_string(address) + _osc_string(tags) + payload


def _read_string(data, offset):
    end = data.index(b"\x00", offset)
    value = data[offset:end].decode("utf-8", errors="replace")
    return value, (end + 4) & ~3


def decode_message(data):
    """Return (address, [args]) for a single OSC message."""
    address, offset = _read_string(data, 0)
    tags, offset = _read_string(data, offset)
    args = []
    for tag in tags[1:]:
        if tag == "i":
            args.append(struct.unpack_from(">i", data, offset)[0])
            offset += 4
        elif tag == "f":
            args.append(struct.unpack_from(">f", data, offset)[0])
            offset += 4
        elif tag == "s":
            value, offset = _read_string(data, offset)
            args.append(value)
        elif tag == "b":
            size = struct.unpack_from(">i", data, offset)[0]
            offset += 4
            args.append(data[offset:offset + size])
            offset += size + (-size % 4)
        else:
            raise ValueError(f"Unsupported OSC type tag: {tag}")
    return address, args


class OscSender:
    """Fire-and-forget UDP sender for OSC messages."""

    # Keep datagrams well below the UDP limit; UE's OSC server drops larger ones.
    MAX_DATAGRAM = 8192

    def __init__(self, host="127.0.0.1", port=8000):
        self.address = (host, port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, address, *args):
        packet = encode_message(address, *args)
        if len(packet) > self.MAX_DATAGRAM:
            raise ValueError(f"OSC message {address} too large ({len(packet)} bytes)")
        self._sock.sendto(packet, self.address)

    def close(self):
        self._sock.close()

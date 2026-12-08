"""Process-local compatibility between legacy AirSim RPC and MessagePack C.

Never modifies site-packages. Only run with the isolated .venv-msgpack Python.
Keep legacy outbound raw encoding; inbound STR decodes as UTF-8, BIN stays bytes.
"""
import msgpack


def install():
    from msgpackrpc.transport import tcp
    if not msgpack.Unpacker.__module__.startswith("msgpack._cmsgpack"):
        raise RuntimeError("C MessagePack bulunamadi. .venv-msgpack Python kullanilmali.")
    if getattr(tcp.BaseSocket, "_fast_msgpack_installed", False):
        return

    def initialize(self, stream, encodings):
        if encodings[0] not in (None, "utf-8", "utf_8") or encodings[1] not in (None, "utf-8", "utf_8"):
            raise ValueError("Only legacy UTF-8/raw RPC encodings are supported")
        self._stream = stream
        self._packer = msgpack.Packer(use_bin_type=False, default=lambda x: x.to_msgpack())
        self._unpacker = msgpack.Unpacker(raw=encodings[1] is None,
                                         strict_map_key=False,
                                         max_buffer_size=256 * 1024 * 1024)

    tcp.BaseSocket.__init__ = initialize
    tcp.BaseSocket._fast_msgpack_installed = True


def metadata():
    import sys
    return {"python": sys.executable, "version": getattr(msgpack, "__version__", str(getattr(msgpack, "version", "unknown"))),
            "unpacker": msgpack.Unpacker.__module__, "module_path": msgpack.__file__}


if __name__ == "__main__":
    import runpy
    import sys
    from pathlib import Path
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python msgpack_fast.py run_parkur.py [arguments]")
    install()
    print("[MessagePack]", metadata(), flush=True)
    script = Path(sys.argv[1]).resolve()
    sys.argv = [str(script)] + sys.argv[2:]
    runpy.run_path(str(script), run_name="__main__")

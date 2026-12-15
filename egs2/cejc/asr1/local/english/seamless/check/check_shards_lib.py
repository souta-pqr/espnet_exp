import numpy as np
def read_wav(b):
    """RIFF を手で読む（wave は浮動小数を読めない）．1 チャネル目を [-1, 1] の float32 で返す"""
    import struct
    assert b[:4] == b"RIFF" and b[8:12] == b"WAVE"
    i, fmt = 12, None
    while i + 8 <= len(b):
        cid, sz = b[i:i + 4], struct.unpack("<I", b[i + 4:i + 8])[0]
        if cid == b"fmt ": tag, ch, sr, _, _, bits = struct.unpack("<HHIIHH", b[i + 8:i + 24]); fmt = (tag, bits)
        if cid == b"data":
            d = b[i + 8:i + 8 + sz]
            if fmt[0] == 3 and fmt[1] == 32: a = np.frombuffer(d[:len(d) // (4 * ch) * 4 * ch], "<f4")
            elif fmt[0] == 1 and fmt[1] == 16: a = np.frombuffer(d[:len(d) // (2 * ch) * 2 * ch], "<i2").astype(np.float32) / 32768
            else: raise ValueError(f"fmt {fmt}")
            return sr, ch, a.reshape(-1, ch)[:, 0], f"{fmt[0]}/{fmt[1]}"
        i += 8 + sz + (sz & 1)
    raise ValueError("no data")

import hashlib

import numpy as np


def decode_lmp(raw):
    """Return header metadata and per-command arrays. No frame offset is assumed."""
    if len(raw) < 12:
        raise ValueError("truncated header")
    if raw.startswith(b"FORM"):
        raise ValueError("Unexpected ZDoom container")
    offset = 0
    if raw.startswith(b"\xffPR+UM\x00\x01\x01\x00\x08UMAPINFO"):
        offset = 27  # ignore eight-byte map lump
    if len(raw) <= offset:
        raise ValueError("truncated extended header")
    version = raw[offset]
    if 0 <= version <= 4:
        skill, episode, mapnum = raw[offset : offset + 3]
        deathmatch = console = 0
        flags_offset, flags_len = offset + 3, 4
    elif 104 <= version <= 111:
        if version == 110:
            raise ValueError("TASDoom demo version")
        skill, episode, mapnum, deathmatch = raw[offset + 1 : offset + 5]
        console = raw[offset + 8]
        flags_offset, flags_len = offset + 9, 4
    elif version in (200, 201, 202, 203, 210, 211, 212, 213, 214, 221):
        signature = raw[offset + 1 : offset + 7]
        if signature not in (b"\x1dBoom\xe6", b"\x1dMBF\xe6\0"):
            raise ValueError("unrecognized Boom/MBF signature")
        implicit = version == 221 or (version == 203 and signature == b"\x1dBoom\xe6")
        header = offset + (7 if implicit else 8)
        if header + 5 >= len(raw):
            raise ValueError("truncated Boom header")
        skill, episode, mapnum, deathmatch, console = raw[header : header + 5]
        options = header + 5
        option_bytes = 256 if version == 200 else 64
        if version == 221:
            if options + 21 >= len(raw):
                raise ValueError("truncated MBF21 options")
            option_bytes = 21 + raw[options + 20]
        flags_offset, flags_len = options + option_bytes, 32
    else:
        raise ValueError(f"unsupported demo header 0x{version:02x}")

    if skill > 4 or not (1 <= episode <= 9 and 1 <= mapnum <= 99):
        raise ValueError("invalid starting map or skill")
    flags = raw[flags_offset : flags_offset + flags_len]
    if (
        len(flags) != flags_len
        or deathmatch
        or console > 3
        or flags != bytes(console) + b"\x01" + bytes(flags_len - console - 1)
    ):
        raise ValueError("invalid or non-solo player flags")
    start = flags_offset + flags_len
    width = 5 if version in (111, 214, 221) else 4
    markers = raw[start::width].find(b"\x80")
    if markers <= 0:
        raise ValueError("missing aligned end marker or empty demo")
    cmd = np.frombuffer(raw, dtype=np.uint8, offset=start, count=markers * width).reshape(markers, width)
    forward, side = cmd[:, 0].view(np.int8), cmd[:, 1].view(np.int8)
    turn = (
        cmd[:, 2].view(np.int8).astype(np.int16) << 8
        if width == 4
        else cmd[:, 2].astype(np.int16) | (cmd[:, 3].astype(np.int16) << 8)
    )
    buttons = cmd[:, -1]
    special = (buttons & 128) != 0
    buttons8 = np.column_stack(
        (
            forward > 0,
            forward < 0,
            side < 0,
            side > 0,
            turn > 0,
            turn < 0,
            (buttons & 1) != 0,
            (buttons & 2) != 0,
        )
    ).astype(np.uint8)
    buttons8[special, 6:] = 0
    end = start + markers * width + 1
    meta = {
        "num_tics": markers,
        "start_episode": episode,
        "start_map": mapnum,
        "skill": skill + 1,
        "demo_version": version,
        "command_bytes": width,
        "num_special_tics": int(special.sum()),
        "recording_sha256": hashlib.sha256(raw[:end]).hexdigest(),
    }
    arrays = dict(
        forward=forward,
        side=side,
        angleturn=turn,
        button_flags=buttons,
        buttons8=buttons8,
        valid=~special,
    )
    return meta, arrays

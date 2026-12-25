"""Relink only the software camera of the existing DSDA sensor build, never edit the original."""

import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs/uvmax_chase"


def build(tree=(HERE / ".build")):
    OUT.mkdir(exist_ok=True, parents=True)
    work = tree / "build/src"
    config = work / "CMakeFiles/dsda-doom.dir"
    flags = dict(
        s.split(" = ", 1) for s in (config / "flags.make").read_text().splitlines() if " = " in s
    )
    src = (tree / "dsda-doom-0.27.5/prboom2/src/r_main.c").read_text()

    def once(s, a, b):
        assert s.count(a) == 1, a
        return s.replace(a, b)

    src = once(
        src,
        "void R_RenderPlayerView (player_t* player)\n{",
        """#include "uvmax_chase_view.h"
void R_RenderPlayerView (player_t* player)
{
  fixed_t ox=viewx, oy=viewy, oz=viewz;
  int type=walkcamera.type;
  uv_chase();""",
    )
    src = once(
        src,
        "    centery = viewheight / 2;\n    if (raven || dsda_MouseLook())",
        "    centery = viewheight * 36 / 100;\n    if (raven || dsda_MouseLook())",
    )
    mark = "    DSDA_REMOVE_CONTEXT(sf_draw_scene);\n  }\n}"
    src = once(src, mark, mark[:-1] + "  viewx=ox; viewy=oy; viewz=oz; walkcamera.type=type;\n}")
    with tempfile.TemporaryDirectory() as td:
        c = Path(td) / "r_main.c"
        c.write_text(src)
        obj = str(c.with_suffix(".o"))
        args = ["/usr/bin/cc", "-I" + str(HERE)]
        for k in ("C_DEFINES", "C_INCLUDES", "C_FLAGS"):
            args.extend(shlex.split(flags[k]))
        subprocess.run(args + ["-c", str(c), "-o", obj], cwd=work, check=True)
        link = shlex.split((config / "link.txt").read_text())
        link[link.index("CMakeFiles/dsda-doom.dir/r_main.c.o")] = obj
        link[link.index("-o") + 1] = str(OUT / "dsda-chase")
        subprocess.run(link, cwd=work, check=True)
        shutil.copyfile(tree / "build/dsda-doom.wad", OUT / "dsda-doom.wad")


if __name__ == "__main__":
    build()

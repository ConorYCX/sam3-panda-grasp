#!/usr/bin/env python3
"""Burn the agent's thought, action and observation into a recorded run.

``run_agent.py --record`` writes ``overview.mp4`` plus an ``agent_log.json``
whose steps carry ``frame_start`` / ``frame_end``. This script walks the video
frame by frame, draws a terminal-style panel to the right of the scene and
writes an annotated mp4, so a viewer watches the arm and reads what the agent
decided at the same time. The README GIF is made from that mp4 with ffmpeg.

Frame numbers, not wall-clock time, drive the overlay: segmentation and LLM
calls do not advance simulated time, so only the frame counter written by
``RobotTools._on_step`` lines up with what the video actually shows.

Panel lines appear one at a time, like a terminal echoing output, and every
step freezes on its last frame long enough to be read, so the annotated video
runs longer than the raw recording.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FALLBACK_FONTS = ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",)

BG = (16, 18, 23)
FG = (222, 226, 232)
DIM = (128, 134, 145)
ACCENT = (86, 182, 194)
GOOD = (126, 200, 138)
WARN = (224, 176, 104)

PAD = 12
LINE = 17
GAP = 10
MAX_THOUGHT_LINES = 3


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    """Pick the Simplified Chinese face of a .ttc, falling back to any usable font."""
    for candidate in (path, *FALLBACK_FONTS):
        if not Path(candidate).exists():
            continue
        if candidate.endswith(".ttc"):
            for index in range(12):
                try:
                    font = ImageFont.truetype(candidate, size, index=index)
                except OSError:
                    break
                if "SC" in font.getname()[0]:
                    return font
            return ImageFont.truetype(candidate, size, index=0)
        return ImageFont.truetype(candidate, size)
    raise SystemExit(f"no usable font; pass --font (tried {path})")


def wrap(text: str, font: ImageFont.FreeTypeFont, width: int, limit: int) -> list[str]:
    """Greedy wrap by measured pixel width, clipped to ``limit`` lines."""
    lines: list[str] = []
    current = ""
    for char in text:
        if font.getlength(current + char) > width:
            lines.append(current)
            current = char
            if len(lines) == limit:
                lines[-1] = lines[-1][:-1] + "…"
                return lines
        else:
            current += char
    if current:
        lines.append(current)
    return lines


def format_action(action: dict | None) -> str:
    if not action:
        return "Final Answer"
    tool = action.get("tool", "?")
    args = action.get("args") or {}
    if not args:
        return f"{tool}()"
    inner = ", ".join(f"{key}={json.dumps(value, ensure_ascii=False)}"
                      for key, value in args.items())
    return f"{tool}({inner})"


def summarize_observation(tool: str, observation: dict | None) -> str:
    """One line per tool: the fields a reader actually checks."""
    if not isinstance(observation, dict):
        return ""
    if tool == "list_scene_objects":
        return f"{observation.get('count', '?')} 个物体"
    if tool == "capture_and_segment":
        parts = []
        for role in ("cube", "basket"):
            segment = observation.get(role)
            if isinstance(segment, dict):
                parts.append(f"{role} {segment.get('mask_pixels', '?')}px"
                             f" {float(segment.get('score', 0)):.2f}")
        return " · ".join(parts)
    if tool == "plan_grasps":
        return (f"{observation.get('total_raw_candidates', '?')} 候选 → "
                f"{observation.get('executable_count', '?')} 可执行")
    if tool == "execute_grasp":
        body = observation.get("object_body", "")
        return f"{observation.get('status', '?')}" + (f" · {body}" if body else "")
    if tool == "check_success":
        return (f"success={observation.get('success')} · "
                f"{observation.get('basket_name', '')}").strip(" ·")
    if "status" in observation:
        return str(observation["status"])
    return ""


# (colour while the tool runs, colour once it returned) per line kind
SHADES = {"head": (ACCENT, DIM), "action": (ACCENT, FG), "thought": (FG, DIM)}
DONE_TICK = 10 ** 9  # a tick at which a step has revealed every line


def step_head(step: dict, font: ImageFont.FreeTypeFont,
              width: int) -> list[tuple[str, str]]:
    """Header, action and thought lines: what the agent decided before the tool ran."""
    lines = [(f"Step {step['step']}", "head")]
    for line in wrap(format_action(step.get("action")), font, width, 2):
        lines.append((line, "action"))
    for line in wrap(str(step.get("thought", "")), font, width, MAX_THOUGHT_LINES):
        lines.append((line, "thought"))
    return lines


def step_tail(step: dict, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    """Observation summary lines: only known once the tool has returned."""
    tool = (step.get("action") or {}).get("tool", "")
    summary = summarize_observation(tool, step.get("observation"))
    return wrap(summary, font, width, 2) if summary else []


def visible_lines(head: list[tuple[str, str]], tail: list[str], tick: int,
                  exec_tick: int, interval: int
                  ) -> tuple[list[tuple[str, tuple[int, int, int]]], bool]:
    """Lines revealed at ``tick``, coloured by whether the tool is still running.

    One line appears every ``interval`` output frames, like a terminal echoing
    output: the decision lines first, the observation lines only after the tool
    returned at ``exec_tick``.
    """
    running = tick < exec_tick
    shown = min(len(head), tick // interval + 1)
    lines = [(text, SHADES[kind][0] if running else SHADES[kind][1])
             for text, kind in head[:shown]]
    if running:
        if shown == len(head):
            lines.append(("…", WARN))
    else:
        done = min(len(tail), (tick - exec_tick) // interval + 1)
        lines.extend((text, GOOD) for text in tail[:done])
    return lines, running


def build_timeline(steps: list[dict], plans: list[tuple[list, list]],
                   total_frames: int, interval: int, hold: int
                   ) -> list[tuple[int, int, int, int]]:
    """Output frames as (source_frame, step_index, tick, exec_tick).

    A step owns the source frames between its ``frame_start`` and
    ``frame_end``; the panel's reveal clock counts output frames inside that
    step. When the text needs longer than the tool actually ran, or when the
    reader needs a pause, the last source frame is repeated — that is what
    stretches the annotated video past the raw recording.
    """
    timeline: list[tuple[int, int, int, int]] = []
    cursor = 0
    for index, (step, (head, tail)) in enumerate(zip(steps, plans)):
        start = min(int(step.get("frame_start", 0)), total_frames)
        end = min(max(int(step.get("frame_end", start)), start), total_frames)
        # Frames before this step starts: keep the previous step on screen, done.
        while cursor < start:
            timeline.append((cursor, index - 1, DONE_TICK, 0))
            cursor += 1
        source = end - cursor
        exec_tick = max(source, len(head) * interval)
        for tick in range(exec_tick + len(tail) * interval + hold):
            offset = min(tick, source - 1) if source > 0 else -1
            timeline.append((max(cursor + offset, 0), index, tick, exec_tick))
        cursor += source
    while cursor < total_frames:
        timeline.append((cursor, len(steps) - 1, DONE_TICK, 0))
        cursor += 1
    return timeline


def render_panel(blocks: list[tuple[list[tuple[str, tuple[int, int, int]]], bool]],
                 size: tuple[int, int], font: ImageFont.FreeTypeFont) -> np.ndarray:
    """Terminal-style panel: newest blocks that fit, oldest ones scroll off the top."""
    width, height = size
    panel = Image.new("RGB", size, BG)
    draw = ImageDraw.Draw(panel)

    heights = [len(lines) * LINE + GAP for lines, _ in blocks]
    total, first = 0, len(blocks)
    for index in range(len(blocks) - 1, -1, -1):
        if total + heights[index] > height - 2 * PAD:
            break
        total += heights[index]
        first = index

    y = PAD
    for index in range(first, len(blocks)):
        lines, running = blocks[index]
        draw.rectangle([PAD - 6, y, PAD - 4, y + heights[index] - GAP],
                       fill=ACCENT if running else (60, 64, 72))
        for line, colour in lines:
            draw.text((PAD, y), line, font=font, fill=colour)
            y += LINE
        y += GAP
    return np.asarray(panel)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log", type=Path, required=True, help="agent_log.json")
    parser.add_argument("--video", type=Path, required=True, help="overview.mp4")
    parser.add_argument("--output", type=Path, required=True, help="annotated mp4")
    parser.add_argument("--panel-width", type=int, default=340)
    parser.add_argument("--height", type=int, default=360, help="scene height in the output")
    parser.add_argument("--font", default=DEFAULT_FONT)
    parser.add_argument("--font-size", type=int, default=13)
    parser.add_argument("--line-interval", type=int, default=6,
                        help="output frames between two panel lines appearing")
    parser.add_argument("--hold", type=int, default=12,
                        help="output frames to freeze after each step so it can be read")
    args = parser.parse_args(argv)

    log = json.loads(args.log.read_text(encoding="utf-8"))
    steps = log["steps"]
    font = load_font(args.font, args.font_size)

    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 20.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    scene_width = int(round(args.height * 4 / 3))
    size = (scene_width + args.panel_width, args.height)

    inner = args.panel_width - 2 * PAD - 6
    plans = [(step_head(step, font, inner), step_tail(step, font, inner))
             for step in steps]
    finished = [visible_lines(head, tail, DONE_TICK, 0, args.line_interval)
                for head, tail in plans]
    timeline = build_timeline(steps, plans, total_frames,
                             args.line_interval, args.hold)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise SystemExit(f"cannot write {args.output}")

    scene = None
    read_index = -1
    written = 0
    for source_frame, index, tick, exec_tick in timeline:
        while read_index < source_frame:
            ok, frame = capture.read()
            if not ok:
                break
            read_index += 1
            scene = cv2.resize(frame, (scene_width, args.height),
                               interpolation=cv2.INTER_AREA)
        if scene is None:
            continue
        blocks = list(finished[:index]) if index > 0 else []
        if index >= 0:
            blocks.append(visible_lines(*plans[index], tick, exec_tick,
                                        args.line_interval))
        canvas = np.zeros((args.height, size[0], 3), np.uint8)
        canvas[:, :scene_width] = scene
        canvas[:, scene_width:] = render_panel(
            blocks, (args.panel_width, args.height), font)[:, :, ::-1]
        writer.write(canvas)
        written += 1

    capture.release()
    writer.release()
    print(f"{written} frames -> {args.output} ({size[0]}x{size[1]}, {fps:.0f} fps, "
          f"{written / fps:.1f} s; source {total_frames} frames)")
    for step in steps:
        print(f"  step {step['step']:>2}: frames {step.get('frame_start', 0):>4}"
              f"-{step.get('frame_end', 0):>4}  {format_action(step.get('action'))[:60]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

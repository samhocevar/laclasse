#!/usr/bin/env python

import click
import click_log
import logging
import yaml
import glob
import cv2
import numpy as np
import random
import re
import sys
import os
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw, ImageFont, ImageText
import glymur

# Ignore OpenJPEG warnings caused by DCI constraints
import warnings
warnings.filterwarnings(
    "ignore",
    message='(?s).*OpenJPEG.*limited.*quality.*',
    category=UserWarning,
)

# FIXME: This is really awful
gimp_dir = 'C:/Program Files/GIMP 3/bin'
if os.path.isdir(gimp_dir):
    orig_dir = os.getcwd()
    os.add_dll_directory(gimp_dir)
    os.chdir(gimp_dir)
from cairosvg import svg2png
if os.path.isdir(gimp_dir):
    os.chdir(orig_dir)

from itertools import accumulate, islice
from collections import namedtuple
from math import sin, cos, radians, sqrt, ceil, prod
import concurrent.futures as futures
from pathlib import Path

logger = logging.getLogger(__name__)
click_log.basic_config(logger)

Point = namedtuple('Point', 'x, y')
Rect = namedtuple('Rect', 'w, h')
Area = namedtuple('Area', 'x, y, w, h')

CONTAINERS = {
    '2kflat':  Rect(1998, 1080),
    '2kscope': Rect(2048, 858),
    '4kflat':  Rect(3996, 2160),
    '4kscope': Rect(4096, 1716),
    'bluray':  Rect(1920, 1080),
    # This has no official name, but it's a 1920-wide render with no black bars
    '1920':    Rect(1920, 916),
}

# FIXME: This is hardcoded for now, find an elegant way to make
# it possible for anyone to generate their own movie.
ROOT = Path.home() / 'laclasse'

DESC = ROOT / 'data/laclasse.yaml'
SUBS = ROOT / 'data/subtitles.yaml'

DATA_ROOT = ROOT / 'data'
DUMP_ROOT = ROOT / 'dump-dvd'
RENDER_ROOT = ROOT / 'render'

SEARCH_ROOTS = (
    ROOT / 'clips/png48-linear',
    ROOT / 'clips/jpeg-best',
    ROOT / 'clips/png-good',
    ROOT / 'clips/jpeg-good',
    ROOT / 'clips/jpeg-fast',
    #ROOT / 'clips/new',
    #ROOT / 'clips/good',
)

WHITE = (255, 255, 255)
GRAY = (127, 127, 127)
RED = (255, 127, 127)
PURPLE = (255, 0, 255)
GREEN = (127, 255, 127)
YELLOW = (255, 255, 127)

def cv2_dither_matrix(width, height):
    bayer = np.array([[ 0, 32,  8, 40,  2, 34, 10, 42],
                      [48, 16, 56, 24, 50, 18, 58, 26],
                      [12, 44,  4, 36, 14, 46,  6, 38],
                      [60, 28, 52, 20, 62, 30, 54, 22],
                      [ 3, 35, 11, 43,  1, 33,  9, 41],
                      [51, 19, 59, 27, 49, 17, 57, 25],
                      [15, 47,  7, 39, 13, 45,  5, 37],
                      [63, 31, 55, 23, 61, 29, 53, 21]]).astype(np.float32) / 64.0
    return np.tile(bayer, (int(ceil(height / bayer.shape[0])),
                           int(ceil(width / bayer.shape[1]))))[:height,:width]


def cv2_color(r, g, b):
    return (b / 255.0, g / 255.0, r / 255.0)


def cv2_to_srgb8(img):
    img = np.clip(img, 0.0, 1.0)
    srgb = np.where(img <= 0.0031308,
                    img * 12.92,
                    1.055 * np.power(img, 1.0 / 2.4) - 0.055)
    return np.round(srgb * 255.0).astype(np.uint8)


_from_srgb8_lut = np.array([x / 12.92 if x <= 0.04045 else pow((x + 0.055) / 1.055, 2.4) for x in (n / 255.0 for n in range(256))]).astype(np.float32)

def cv2_from_srgb8(img):
    return _from_srgb8_lut[img]


def cv2_blend(bg, fg, x, y, opacity=1.0):
    h, w, _ = bg.shape
    sh, sw, _ = fg.shape

    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + sw, w), min(y + sh, h)
    if x1 >= x2 or y1 >= y2:
        return

    sx1, sy1 = x1 - x, y1 - y
    sx2, sy2 = sx1 + (x2 - x1), sy1 + (y2 - y1)

    dst = bg[y1:y2, x1:x2]
    src = fg[sy1:sy2, sx1:sx2]

    if src.shape[2] == 4:
        alpha = src[...,3:4] if opacity == 1.0 else src[...,3:4] * opacity
        dst += alpha * (src[:,:,:3] - dst)
    else:
        dst += src if opacity == 1.0 else (src * opacity)


def cv2_lift_gain_gamma(im, lift, gain, gamma):
    ret = im.copy()
    if lift is not None:
        ret[...,:3] += np.array(lift[::-1]) * (1.0 - ret[...,:3])

    if gain is not None:
        ret[...,:3] *= np.array(gain[::-1])

    if gamma is not None:
        tmp = np.clip(ret[...,:3], 0.0, None)
        ret[...,:3] = np.power(tmp, 1.0 / np.maximum(np.array(gamma[::-1]), 1e-5))

    return np.clip(ret, 0.0, 1.0)


def cv2_tint_midtones(im, colorshift):
    # Compute luma in the 0..1 range
    gray = np.array([0.0722, 0.7152, 0.2126])
    luma = im[...,:3] @ gray

    # Only work in the midtones
    mask = np.exp(-(((luma - 0.5) / 0.35) ** 4))

    ret = im.copy()
    ret[...,:3] += mask[...,np.newaxis] * colorshift[::-1]
    return np.clip(ret[...,:3], 0.0, 1.0)


def cv2_tint_dark(im, color):
    # Compute darkness weight
    gray = np.array([0.0722, 0.7152, 0.2126])
    luma = im[...,:3] @ gray

    w = (1.0 - luma) ** 2.0
    w = w[..., None]
    # Return blend but don't touch alpha if it is there)
    ret = im.copy()
    ret[...,:3] *= (1.0 - w)
    ret[...,:3] += np.array(color) * w
    return ret


def cv2_emboss(im, shift, strength):
    ''' Add highlights and shadows in an image along the alpha channel border. '''
    m1 = np.array([[1.0, 0.0, shift],
                   [0.0, 1.0, shift]])
    emboss = cv2.warpAffine(im[...,3], m1, (im.shape[1], im.shape[0]), flags=cv2.INTER_LINEAR)
    m2 = np.array([[1.0, 0.0, -shift],
                   [0.0, 1.0, -shift]])
    shadow = cv2.warpAffine(im[...,3], m2, (im.shape[1], im.shape[0]), flags=cv2.INTER_LINEAR)
    a = np.maximum(0, im[...,3] - emboss)
    b = np.maximum(0, im[...,3] - shadow)
    bevel = (a - b) * im[...,3] * strength

    ret = im.copy()
    #ret[...,:3] = bevel[...,np.newaxis]
    #return ret
    #ret[...,:3] = 127.0
    ret[...,:3] = np.clip(ret[...,:3] + bevel[...,np.newaxis], 0, 1)
    return ret


def parse_playback(playback):
    sequence = []
    for s in playback.split(','):
        l = [x.strip() for x in s.split('-')]
        match len(l):
            case 1: sequence.append(int(l[0], 10))
            case 2:
                a, b = int(l[0], 10), int(l[1], 10)
                sequence.extend(range(a, b + 1) if a <= b else range(a, b - 1, -1))
            case _: return None
    return sequence


def render_text(text: str, font: str, size: float, border: int=0):
    # FIXME: this is ridiculous, PIL doesn't do antialiasing?!
    SCALE = 4
    image_font = ImageFont.truetype(DATA_ROOT / font, size * SCALE)
    image_text = ImageText.Text(text, image_font)

    left, top, right, bottom = image_text.get_bbox()
    anchor_x, anchor_y = image_text.get_bbox(anchor='ls')[:2]

    im = Image.new('F', (right - left + 2 * border * SCALE, bottom - top + 2 * border * SCALE))
    draw = ImageDraw.Draw(im)
    draw.text((border * SCALE - left, border * SCALE - top), image_text, fill='#fff')
    im = im.resize((im.width // SCALE, im.height // SCALE), Image.LANCZOS)

    # Use rendered text image as an alpha layer for a white image
    return (np.dstack((np.full((im.height, im.width, 3), 1.0),
                       (np.array(im) / 255.0).clip(0.0, 1.0)[...,np.newaxis])),
            (anchor_x // SCALE - border, anchor_y // SCALE - border))


class RenderConfig:
    def __init__(self, project, force, debug, verbose, dry_run, container, ratio, keystone):
        self.project = project
        self.force = force
        self.debug = debug
        self.verbose = verbose
        self.dry_run = dry_run

        # Check aspect ratio before actual image format
        if ':' in ratio:
            a, b = ratio.split(':')
            self.target_ratio = float(a) / float(b)
        else:
            self.target_ratio = float(ratio)
        self.target_keystone = keystone

        # Get media size from the requested container name.
        if container not in CONTAINERS:
            raise Exception(f'Unknown container {container}')
        self.media_size = CONTAINERS[container]
        self.container = container

        # Compute target image size from the requested container and aspect ratio. Resulting
        # image may be either letterboxed or pillarboxed.
        adjusted_w = 4 * int(round(self.media_size[1] * self.target_ratio / 4))
        adjusted_h = 4 * int(round(self.media_size[0] / self.target_ratio / 4))
        self.target_size = (self.media_size[0], adjusted_h) if adjusted_h <= self.media_size[1] else \
                           (adjusted_w, self.media_size[1]) if adjusted_w <= self.media_size[0] else \
                           self.media_size

        dirname = project or container
        self.render_root = RENDER_ROOT / dirname
        self.debug_root = RENDER_ROOT / f'{dirname}-debug'


class Renderer:

    def __init__(self, config, max_workers):
        with open(DESC, encoding='utf-8') as f:
            data = yaml.safe_load(f)

        # FIXME: This is broken, it should go in the Config object instead
        self.config = config
        self.presets = data['presets']
        self.chapters = data['chapters']
        self.movies = data['movies']

        with open(SUBS, encoding='utf-8') as f:
            data = yaml.safe_load(f)
        self.subs = list(sorted((int(s['start']), int(s['end']), list(s.items())) for s in data['subtitles'] if 'start' in s))

        self._executor = futures.ProcessPoolExecutor(max_workers=max_workers,
                                                     initializer=self._init_worker)


    def safe_pooled_map(self, fn, items):
        it = iter(items)
        limit = self._executor._max_workers
        pending = { self._executor.submit(fn, arg) for arg in islice(it, limit) }
        try:
            # This convoluted piece of code is there because a Python 3.13 bug
            # causes cancel_futures to not work properly.
            while pending:
                done, pending = futures.wait(pending, return_when=futures.FIRST_COMPLETED)
                for f in done:
                    yield f.result()
                    try:
                        pending.add(self._executor.submit(fn, next(it)))
                    except StopIteration:
                        pass
            #for f in futures.as_completed([self._executor.submit(fn, arg) for arg in it]):
            #    if f.done():
            #        yield f.result()
            #    else:
            #        raise f.exception()
        except Exception:
            self._executor.shutdown(wait=False, cancel_futures=True)
            raise


    @staticmethod
    def _init_worker():
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)


class Segment:
    def __init__(self, config, subs, presets, chapter, desc):
        self.id = desc.get('id', 'unknown')
        self.chapter_id = chapter.get('id', 'unknown')
        self.config = config
        self.subs = subs
        self.presets = presets
        if re.match('^[0-9]+$', self.id):
            self.start = int(self.id, 10)
        else:
            self.start = 0
        self.desc = desc
        self.count = desc.get('count', 0)
        self.clips = desc.get('clips', [])

        if '2k' in config.container: # Presumably targeting a DCP FIXME: find a better heuristic, lol
            self.output_extension = '.j2c'
        else:
            self.output_extension = '.jpeg'
        self.output_dir = config.render_root / self.chapter_id / self.id
        self.debug_dir = config.debug_root / self.chapter_id / self.id
        self._orig_files = None # Lazily loaded

    def has_movie(self, movie):
        return any(m in c.get('movie', '') for c in self.clips for m in movie.split(','))

    def has_property(self, prop):
        return any(prop in c for c in self.clips)

    def orig_file(self, n):
        if self._orig_files is None:
            # Find original image
            dumpdir = glob.glob(f'{DUMP_ROOT}/{self.id}-*')
            if not dumpdir:
                logger.warn(f'{self.chapter_id}-{self.id}: cannot find source directory in {DUMP_ROOT}')
                self._orig_files = []
                return None
            self._orig_files = glob.glob(f'{dumpdir[0]}/*')
            if len(self._orig_files) != self.count:
                logger.warn(f'{self.chapter_id}-{self.id}: need {self.count} frames but dump directory has {len(self._orig_files)}')
        return self._orig_files[n] if n < len(self._orig_files) else None


    def render_all(self, renderer):

        if not self.config.dry_run:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            if self.config.debug:
                self.debug_dir.mkdir(parents=True, exist_ok=True)
                (self.config.debug_root / 'debug').mkdir(parents=True, exist_ok=True)

        # XXX: Ensure the list of original files is cached, otherwise each
        # pool worker will do it again and again. Not very elegant.
        self.orig_file(0)

        with click.progressbar(renderer.safe_pooled_map(self.render_frame, range(self.count)),
                               label=f'{self.chapter_id}-{self.id}',
                               show_pos=True,
                               length=self.count) as p:
            for n, ok in enumerate(p):
                if not self.config.verbose:
                    #print('.' if not n or n % 10 else str(n), end='')
                    sys.stdout.flush()


    def render_frame(self, n: int):

        f = Frame(self.config, self, n)

        # Skip existing files
        if not self.config.force and f.is_uptodate():
            return

        f.render()

        if not self.config.dry_run:
            f.save()

        return True


class Frame:
    def __init__(self, config, segment, n):
        self.n = n
        self.config = config
        self.segment = segment
        self.output_file = segment.output_dir / f'img{segment.start+n:06d}{segment.output_extension}'

        # These settings should only be used when debugging
        self.debug_file = segment.debug_dir / f'img{segment.start+n:06d}.jpeg'

        # The debug canvas; make sure dimensions are multiples of 4
        canvas = Rect(1920, 1080)
        orig = Rect(750, 358)
        info_w = 600
        margin = 20

        self.debug_margin = margin

        # Remaining area for the movie media container
        main_area = Rect(canvas.w - info_w - margin * 3, canvas.h - orig.h - margin * 3)
        s = min(main_area.w / config.media_size[0], main_area.h / config.media_size[1])
        dy = int((canvas.h - s * config.media_size[1] - orig.h) / 3)

        self.debug_media = Area(margin + int(round((main_area.w - s * config.media_size[0]) / 2)),
                                dy,
                                int(round(s * config.media_size[0])),
                                int(round(s * config.media_size[1])))
        # Area for the new movie in the debug image
        self.debug_movie = Area(self.debug_media.x + int(round(s / 2 * (config.media_size[0] - config.target_size[0]))),
                                self.debug_media.y + int(round(s / 2 * (config.media_size[1] - config.target_size[1]))),
                                int(round(s * config.target_size[0])),
                                int(round(s * config.target_size[1])))
        # Area for the original movie (letterbox removed)
        self.debug_orig = Area(margin + (main_area.w - orig.w) // 2,
                               dy + self.debug_media.h + dy,
                               orig.w, orig.h)
        # Thumbnails on the right
        self.debug_tn_w = 320
        self.debug_tn_h = 240
        self.debug_newline = int(self.debug_tn_h / 8)
        self.debug_x = margin + main_area.w + margin
        self.debug_y = margin
        self.debug_size = canvas
        # Font sizes
        self.debug_font = cv2.FONT_HERSHEY_SIMPLEX
        self.debug_large = self.debug_tn_h / 240
        self.debug_small = self.debug_tn_h / 320


    def debug_text(self, text, size=None, color=GRAY, dx=0, dy=0, newline=True):
        size = size or self.debug_small
        cv2.putText(self.debug_image, text, (self.debug_x + dx, self.debug_y + dy + 25), self.debug_font, size, color[::-1], 3)
        if newline:
            self.debug_y += self.debug_newline * (1 + text.count('\n'))


    def is_uptodate(self):
        return self.output_file.is_file() and (not self.config.debug or self.debug_file.is_file())


    def render(self):

        if self.config.debug:
            self.debug_image = np.zeros((self.debug_size.h, self.debug_size.w, 3), np.uint8)

            # Blit original dumped image
            w, h = self.debug_orig.w, self.debug_orig.h
            x, y = self.debug_orig.x, self.debug_orig.y
            orig = self.segment.orig_file(self.n)
            if orig is not None:
                # XXX: imread does not handle UTF-8 paths!
                #src = cv2.imread(orig)
                src = cv2.imdecode(np.fromfile(orig, dtype=np.uint8), cv2.IMREAD_COLOR)
                if src.shape[1] != w or src.shape[0] != h:
                    src = cv2.resize(src, (w, h), interpolation=cv2.INTER_LANCZOS4)
                cv2_blend(self.debug_image, src, x, y)
                cv2.putText(self.debug_image, f'Original: {self.debug_orig.w}x{self.debug_orig.h} ({self.debug_orig.w/self.debug_orig.h:.2f}:1)',
                            (x + self.debug_orig.w + self.debug_margin, y + self.debug_orig.h), self.debug_font, self.debug_small, GRAY[::-1], 3)
            cv2.rectangle(self.debug_image, (x-1, y-1), (x+w, y+h), YELLOW[::-1], 1)

            # Text information
            self.debug_text(f'S.{self.segment.start:06d} ({self.segment.count})', size=self.debug_large, color=WHITE, newline=False)
            self.debug_text(f'F.{self.segment.start+self.n:06d} (+{self.n})', dx=300, size=self.debug_large, color=GREEN)

            if self.config.target_size != self.config.media_size:
                w, h = self.config.media_size
                self.debug_text(f'Media: {w}x{h} ({w/h:.2f}:1) {self.config.container}')
            w, h = self.config.target_size
            self.debug_text(f'Target: {w}x{h} ({w/h:.2f}:1)')
            if scenes := self.segment.desc.get('scenes'):
                self.debug_text(f'Scenes: {" ".join(scenes)}')
            if self.config.target_keystone != (0, 0):
                l, r = self.config.target_keystone
                self.debug_text(f'Keystone: left {l * 100:.2f}% right {r * 100:.2f}%')

            for a, b, sub in self.segment.subs:
                if self.segment.start+self.n < a or self.segment.start+self.n > b:
                    continue
                for k, v in sub:
                    if k in ('start', 'end'):
                        continue
                    self.debug_text(f'Subtitles ({k}):')
                    self.debug_text(v, color=PURPLE)

        errors = []
        clips = []

        # Enumerate clips
        for i, c in enumerate(self.segment.clips):

            # Compute opacity early on; if it is zero, we can bail out quickly
            opacity = 1.0
            if l := c.get('fade-in'):
                t = np.clip((self.n - l[0]) / (l[1] - l[0]), 0.0, 1.0)
                t = t * t * (3 - 2 * t)
                opacity = min(opacity, t)
            if l := c.get('fade-out'):
                t = np.clip((l[1] - self.n) / (l[1] - l[0]), 0.0, 1.0)
                t = t * t * (3 - 2 * t)
                opacity = min(opacity, t)
            if opacity <= 0.0:
                continue

            transforms = tuple(filter(None, re.split('\\s+', c.get('transform', ''))))

            # Seed a reproducible RNG for this specific frame
            np_rng = np.random.default_rng(self.n)

            if svg := c.get('svg'):
                # TEMP test code
                if False:
                    from wand.image import Image
                    with Image(filename=DATA_ROOT / svg, resolution=300) as img:
                        img.depth = 16
                        pixels = img.export_pixels(channel_map='RGB', storage='short')
                        arr = np.asarray(pixels, dtype=np.uint16).reshape((img.height, img.width, 3))

                scrolling = c.get('scrolling', 0)
                tree = ET.parse(DATA_ROOT / svg)
                root = tree.getroot()
                w, h = float(root.get('width')), float(root.get('height'))

                if 'shake' in transforms or 'lightshake' in transforms:
                    # Slightly move the viewport
                    dx, dy = np_rng.normal(0, 0.4 if 'shake' in transforms else 0.2, 2)
                    # Excess shaking for frames 41..44
                    if self.n > 40 and self.n < 45:
                        dy += (2 - abs(self.n - 42.5)) * 70
                else:
                    dx, dy = 0, 0

                scale = max(self.config.target_size[0] / w, self.config.target_size[1] / h)
                motion_blur = 0

                if scrolling == 0:
                    pass
                elif self.n >= scrolling - 1:
                    dy -= self.config.target_size[1] / scale
                    dy += h
                elif scrolling > 1:
                    # dy starts at -target_size.h/scale (completely hidden), ends at height - target_size.h/scale
                    dy -= self.config.target_size[1] / scale
                    dy += h * self.n / (scrolling - 1)

                    # Scrolling speed (pixels per frame) is: scale * h / (scrolling - 1)
                    # At 24fps we assume a 48Hz shutter speed, so blur size is half the scrolling speed,
                    # computed in final image size:
                    motion_blur = int(round(scale * h / (scrolling - 1) / 2))

                root.set('viewBox', f'{dx} {dy} {w} {w / self.config.target_ratio}')
                root.set('width', str(w))
                root.set('height', str(w / self.config.target_ratio))
                png = svg2png(bytestring=ET.tostring(root, encoding='utf-8'), scale=scale)
                src = cv2_from_srgb8(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED))

                if 'shake' in transforms or 'lightshake' in transforms:
                    # Outline the text (just use the first color component)
                    # FIXME: this operation is not iamge size independent
                    _, mask = cv2.threshold(src[...,0], 0.5, 1.0, cv2.THRESH_BINARY)
                    radius = 6
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
                    dilated = cv2.dilate(mask, kernel, iterations=1)
                    outline = cv2.subtract(dilated, mask)
                    dilated = cv2.blur(dilated, (3, 3))
                    #src[...,:3][outline >= 0.8] *= 0.35
                    #src[...,:3][outline >= 0.5] *= 0.35
                    #src[...,:3] = cv2.blur(src[...,:3], (3, 3))
                    #src[...,:3][outline >= 0.5] *= (1.5 - outline[...,None])
                    src[...,:3] *= np.clip(1.5 - 1.2 * outline[...,None], None, 1.0)

                    # Slightly rotate the viewport
                    if 'shake' in transforms:
                        angle = np_rng.normal(0, 0.04)
                        m_rot = cv2.getRotationMatrix2D((src.shape[1] / 2, src.shape[0] / 2), angle, 1.0)
                        src = cv2.warpAffine(src, m_rot, (src.shape[1], src.shape[0]))

                    # Add dust and spots
                    tmp = np.zeros((64, 64, 4)).astype(np.float32)
                    for _ in range(min(np_rng.integers(0, 15, size=3))):
                        alpha = np.zeros(tmp.shape[:2]).astype(np.float32)
                        if np_rng.integers(25) > 0:
                            lx, ly = np_rng.integers(8, 56, size=2)
                            stroke = np_rng.integers(1, 8)
                            op = np_rng.uniform(0.5, 1.0)
                            cv2.line(alpha, (32, 32), (lx, ly), op, stroke)
                            if np_rng.integers(3) == 0:
                                stroke = np_rng.integers(1, 8)
                                cv2.line(alpha, (32, 32), (-lx, -ly), op, stroke)
                        else:
                            for _ in range(np_rng.integers(1, 5)):
                                lx, ly = np_rng.integers(16, 48, size=2)
                                stroke = np_rng.integers(15, 30)
                                op = np_rng.uniform(0.9, 1.0)
                                cv2.line(alpha, (32, 32), (lx, ly), op, stroke)
                        blur = 1 + 2 * np_rng.integers(10)
                        tmp[...,3] = cv2.blur(alpha, (blur, blur))

                        w, h = np_rng.integers(src.shape[0] // 80, src.shape[0] // 20, size=2)
                        tmp = cv2.resize(tmp, (w, h), interpolation=cv2.INTER_LANCZOS4)

                        x = np_rng.integers(0, src.shape[1] - tmp.shape[1])
                        y = np_rng.integers(0, src.shape[0] - tmp.shape[0])
                        cv2_blend(src[...,:3], tmp, x, y)

                    # Add noise
                    if 'shake' in transforms:
                        src[...,:3] += np_rng.normal(0, 0.029, src[...,:3].shape).astype(float)
                        src[...,:3] = cv2.blur(src[...,:3], (5, 5))
                        src[...,:3] += np_rng.normal(0, 0.015, src[...,:3].shape).astype(float)
                    else:
                        src[...,:3] += np_rng.normal(0, 0.012, src[...,:3].shape).astype(float)
                        src[...,:3] = cv2.blur(src[...,:3], (3, 3))
                        src[...,:3] += np_rng.normal(0, 0.005, src[...,:3].shape).astype(float)

                    # Play with brightness
                    if np_rng.uniform(0, 10) < 1.0:
                        opacity *= np_rng.uniform(0.8, 1.0)

                else:
                    src[...,:3] += np_rng.normal(0, 0.003, src[...,:3].shape).astype(float)
                    src[...,:3] = cv2.blur(src[...,:3], (3, 3))
                    #src[...,:3] += np_rng.normal(0, 0.015, src[...,:3].shape).astype(float)

                if motion_blur > 0:
                    src = cv2.blur(src, (1, 1 + motion_blur))

                clips.append((src, int((self.config.target_size[0] - src.shape[1]) / 2), 0, opacity))
                continue

            # If it is a text clip, handle it here
            if text := c.get('text'):
                font, size, pos, frames = c.get('font'), c.get('size'), c.get('pos'), c.get('frames')
                if frames is not None and (self.n < frames[0] or self.n > frames[1]):
                    continue

                if self.config.debug:
                    self.debug_text(f'Clip {i}: "{text}"', color=WHITE)

                # XXX: adjust size in case the aspect ratio is narrower than the original!
                if (λ := (self.config.target_size[0] / self.config.target_size[1]) * self.config.target_ratio) < 1.0:
                    size *= λ

                border = 5
                data, anchor = render_text(text, font, size * self.config.target_size[1] / 100, border=border)
                tx, ty = pos[0] * self.config.target_size[0] / 100, pos[1] * self.config.target_size[1] / 100

                # XXX: debug baseline
                #if self.config.debug:
                #    tmp_image = np.zeros((self.config.target_size[1], self.config.target_size[0], 4), float)
                #    cv2.line(tmp_image, (int(tx), 0), (int(tx), self.config.target_size[1]), (*RED[::-1], 255.0), 1)
                #    cv2.line(tmp_image, (0, int(ty)), (self.config.target_size[0], int(ty)), (*RED[::-1], 255.0), 1)
                #    clips.append((tmp_image, 0, 0, 1.0))

                # We do not use the anchor when padding to the right, so we need to manually add
                # the border value. Not very elegant.
                if tx == 0:   x = (self.config.target_size[0] - data.shape[1]) // 2
                elif tx >= 0: x = int(tx + anchor[0])
                else:         x = int(self.config.target_size[0] - data.shape[1] + tx - 1 + border)

                y = anchor[1] + int(ty if ty >= 0 else self.config.target_size[1] - data.shape[0] + ty - 1)

                # Pre-apply opacity because opacity is actually some kind of alpha blend
                # FIXME: we need to merge everything _before_ adding a single clip to the
                # list, otherwise opacity will accumulate and will be wrong
                data[:,:,3] *= opacity

                text_color = cv2_color(181, 158, 28)
                shadow_color = cv2_color(4, 2, 1)

                # Add a little bit of blur and print a shadow
                data = cv2.blur(data, (3, 3))
                shadow = data.copy()
                shadow[...,:3] = shadow_color
                shadow[...,:3] += np.random.normal(0, 0.005, data[...,:3].shape).astype(float)
                step = 0.4 * self.config.target_size[1] / 100
                for k in range(1, 5):
                    clips.append((shadow, int(x + step * k), int(y + step * k), 1.0))

                #data[...,3] = cv2.blur(data[...,3], (5, 5))

                # XXX: just a little test, like embossing
                #emboss = data.copy()
                #emboss[...,3] = cv2.blur(emboss[...,3], (3, 3))
                #emboss[...,:3] = np.array(text_color) * 0.25
                #clips.append((emboss.copy(), int(x + step / 2), int(y + step / 2), 1.0))
                #emboss[...,:3] = 255.0 - (255.0 - np.array(text_color)) * 0.25
                #clips.append((emboss.copy(), int(x - step / 2), int(y - step / 2), 1.0))

                data[...,:3] = text_color
                data = cv2_emboss(data, shift=step * 0.01, strength=0.2)

                data[...,:3] += np.random.normal(0, 0.039, data[...,:3].shape).astype(float)
                data[...,:3] = cv2.blur(data[...,:3], (3, 3))
                data[...,:3] += np.random.normal(0, 0.025, data[...,:3].shape).astype(float)
                #data = cv2.blur(data, (3, 3))

                clips.append((data, x, y, 1.0))
                continue

            # Otherwise it must be a movie clip
            if clip_movie := c.get('movie'):
                clip_segment, clip_offset = c.get('segment'), c.get('offset')
            else:
                errors.append(f'no movie associated with clip {i}')
                continue

            clip_presets = self.segment.presets.get(clip_movie) or {}

            if self.config.debug:
                self.debug_text(f'Clip {i}: {clip_movie}', color=WHITE)

            clipinfo = []
            fxinfo = []
            todo = []

            if clip_segment is None or clip_offset is None:
                if self.config.debug:
                    self.debug_text(f'Todo: missing segment or offset information', dx=20, color=RED)
                continue

            # Compute source offset
            current_offset = self.n
            sequence = None
            match playback := c.get('playback'):
                case None: pass
                case 'reverse': current_offset = self.segment.count - 1 - self.n
                case _:
                    seq = parse_playback(playback)
                    if seq is None:
                        errors.append(f'cannot parse playback {playback}')
                    elif len(seq) != self.segment.count:
                        errors.append(f'playback length {len(seq)}, expected {self.segment.count}')
                    else:
                        current_offset = seq[self.n]
            if playback is not None:
                fxinfo.append(f'Playback: {re.sub(r'\s+', ' ', playback)}')

            src_offset = clip_offset + current_offset

            clipinfo.append(f'S.{clip_segment} F.{src_offset}') # use computed values from clip if available

            # Find and load image
            src, filename = self.load_image(clip_movie, clip_segment, src_offset)

            if src is None:
                errors.append(f'cannot find image {src_offset:+d} for {clip_movie}/{clip_segment} in {', '.join(map(str, SEARCH_ROOTS))}')
                continue

            if 'woodpanel' in transforms:
                stencil = cv2.imread(DATA_ROOT / 'woodstencil.png', cv2.IMREAD_UNCHANGED).astype(float) / 255.0
                src = np.dstack((src, 1 - stencil[...,3:]))

            # Apply source letterbox cropping if the value is known to us
            if crop := clip_presets.get(f'letterbox-{src.shape[0]}'):
                if crop > 0:
                    src = src[crop:-crop,:]
            if crop := clip_presets.get(f'letterbox-{src.shape[1]}'):
                if crop > 0:
                    src = src[:,crop:-crop]

            # Apply horizontal flip early, it's easier to think with the flipped image
            if 'hflip' in transforms:
                src = cv2.flip(src, 1)

            # encoded_h, encoded_w: the size of the source image on disk, _after_ letterboxing
            # display_h, display_w: the original display size of the source image, after anamorphic stretching
            encoded_h, encoded_w, _ = src.shape
            display_h, display_w = encoded_h, encoded_w

            if self.config.verbose:
                print('  Encoded size:', encoded_w, encoded_h)

            # XXX: apply stretch to DVD images, this is for debugging purposes
            if 'revolution' in clip_movie and display_w == 720:
                display_w = 875
            if 'texas' in clip_movie and display_w == 720:
                display_w = 853
            if 'firecreek' in clip_movie and display_w == 1920:
                display_w = 2543
            if 'arrangement' in clip_movie and display_w == 1280:
                todo.append(f'Must unscale to 960')

            if self.config.verbose:
                print('  Display size:', display_w, display_h)

            clipinfo.append(f'DAR: {display_w/display_h:.2f}:1')

            # The authorised bounds where we can pick our target image
            bounds_x, bounds_y, bounds_w, bounds_h = 0, 0, encoded_w, encoded_h

            # Apply cropping by simply reducing the bounds
            if crop := c.get('crop'):
                values = tuple(map(float, crop.strip().split(' ')))
                if len(values) == 4:
                    left = int(values[0] * bounds_w / 100)
                    right = int(values[1] * bounds_w / 100)
                    top = int(values[2] * bounds_h / 100)
                    bottom = int(values[3] * bounds_h / 100)
                    bounds_x, bounds_w = bounds_x + left, bounds_w - left - right
                    bounds_y, bounds_h = bounds_y + top, bounds_h - top - bottom
                elif len(values) in (1, 2):
                    dx = int(values[0] * bounds_w / 100)
                    dy = int(values[-1] * bounds_h / 100)
                    bounds_x, bounds_w = bounds_x + dx, bounds_w - 2 * dx
                    bounds_y, bounds_h = bounds_y + dy, bounds_h - 2 * dy
                else:
                    errors.append(f'invalid crop {crop}')
                fxinfo.append(f'Crop: {crop}')

            if self.config.verbose:
                print('  Bounds:', bounds_x, bounds_y, bounds_w, bounds_h)

            # Compute pick rectangle aspect ratio (might be different from target aspect
            # ratio because we apply stretching, both from anamorphic encoding and from
            # the clip properties)
            rect_ratio = self.config.target_size[0] / self.config.target_size[1]
            rect_ratio *= encoded_w / display_w
            match stretch := c.get('stretch') or clip_presets.get('stretch'):
                case None: pass
                case _: rect_ratio /= stretch
            if stretch is not None:
                fxinfo.append(f'Stretch: {stretch}')

            if self.config.verbose:
                print('  Pick ratio:', rect_ratio)

            # rect_x, rect_y, rect_w, rect_h: the coordinates where we will actually
            # pick our pixels, preserving desired aspect ratio
            if bounds_w / bounds_h > rect_ratio:
                rect_w, rect_h = int(bounds_h * rect_ratio), bounds_h
            else:
                rect_w, rect_h = bounds_w, int(bounds_w / rect_ratio)
            rect_x, rect_y = bounds_x + (bounds_w - rect_w) // 2, bounds_y + (bounds_h - rect_h) // 2

            if self.config.verbose:
                print('  Initial pick area', rect_x, rect_y, rect_w, rect_h)

            # Apply gravity (when we want to pan to a specific direction)
            match gravity := c.get('gravity') or clip_presets.get('gravity'):
                case None: pass
                case _:
                    for g in gravity.split(' '):
                        match g[0]:
                            case 'r': rect_x += (bounds_w - rect_w) * int(g[1:]) // 200
                            case 'l': rect_x -= (bounds_w - rect_w) * int(g[1:]) // 200
                            case 'd': rect_y += (bounds_h - rect_h) * int(g[1:]) // 200
                            case 'u': rect_y -= (bounds_h - rect_h) * int(g[1:]) // 200
                            case _: errors.append(f'invalid gravity {gravity}')
            if gravity is not None:
                fxinfo.append(f'Gravity: {gravity}')

            # Some parameters cause a zoom effect
            zoom = 1.0

            # Load wave parameters before scaling so that we know how much to zoom in
            wave = 0
            if x := c.get('wave-in'):
                wave = max(wave, x - self.n)
            if x := c.get('wave-out'):
                wave = min(wave, x - self.n)
            if wave != 0:
                # Zoom slightly
                zoom *= 1 + abs(wave) / 400

            # If rotating, we need to scale a bit more!
            rotate = c.get('rotate', 0.0)
            if rotate != 0:
                zoom *= cos(radians(rotate)) + abs(sin(radians(rotate))) * rect_ratio

            # Update pick area according to zoom
            if zoom != 1.0:
                rect_x, rect_w = rect_x + int(rect_w * (1 - 1 / zoom) / 2), int(rect_w / zoom)
                rect_y, rect_h = rect_y + int(rect_h * (1 - 1 / zoom) / 2), int(rect_h / zoom)

            if self.config.verbose:
                print('  Final pick area:', rect_x, rect_y, rect_w, rect_h)

            # Compute the final parameters for scaling. After this step, our frame lies somewhere
            # in there as a rectangle of size config.target_size, but we can apply more effects.
            scale_x, scale_y = self.config.target_size[0] / rect_w, self.config.target_size[1] / rect_h

            if self.config.verbose:
                print('  Scale factor:', scale_x, scale_y)

            final_x = int(rect_x * scale_x)
            final_y = int(rect_y * scale_y)
            final_w = self.config.target_size[0]
            final_h = self.config.target_size[1]
            blit_x = 0
            blit_y = 0

            # Tint effect
            if tint := c.get('tint'):
                src = cv2_tint_midtones(src, tint)
                fxinfo.append(f'Tint: {tint}')

            # Lift/gain/gamma
            lift, gain, gamma = c.get('lift'), c.get('gain'), c.get('gamma')
            if lift is not None or gain is not None or gamma is not None:
                src = cv2_lift_gain_gamma(src, lift, gain, gamma)
                if lift  is not None: fxinfo.append(f'Lift: {lift}')
                if gain  is not None: fxinfo.append(f'Gain: {gain}')
                if gamma is not None: fxinfo.append(f'Gamma: {gamma}')

            # Effet spéciau minable 1
            if 'cheesy-1' in transforms:
                bar_left, bar_right = 0.495, 0.515
                # Transition happens between frames 28 and 50
                if self.n > 28:
                    dt = min(1.0, (self.n - 28) / (50 - 28))
                    dt = 1.0 - pow(1.0 - dt, 2) # smooth transition
                    bar_x = int(final_w * (1 - (1 - bar_left) * dt))
                    bar_w = int(final_w * (bar_right - bar_left))
                    if i == 0:
                        final_x += int((final_w - bar_x) * 0.37)
                        final_w = bar_x
                    if i == 1:
                        blit_x = int(self.config.target_size[0] * (1 - (1 - bar_left) * dt + bar_right - bar_left))
                        final_w = final_w // 2
                        final_x += int(final_w * 0.85)

            # Effet spéciau minable 2
            if 'cheesy-2' in transforms:
                #tint = (0.08, -0.0, -0.0)
                tint = (0.04, -0.02, -0.02)
                #lift = None #(0.1, 0.0, 0.0)
                #gain = None #(1.0, 1.0, 1.0)
                #gamma = (1.0, 0.9, 0.9)
                bar_left, bar_right = 0.530, 0.545
                # Need to preserve the left part of the screen
                if self.n > 197:
                    saved = src[:,rect_x:rect_x+int(rect_w*bar_left)].copy()
                    saved = cv2_tint_dark(saved, tint[::-1])
                    #saved[...,0] = (saved[...,0] - 0.02) / (1 - 0.02)
                    #saved[...,1] = (saved[...,1] - 0.02) / (1 - 0.02)
                    # Push blue and green to the shadows and highlights, and darken reds
                    t = saved[...,0]
                    saved[...,0] = t * t * (3 - 2 * t)
                    t = saved[...,1]
                    saved[...,1] = t * t * (3 - 2 * t)
                    saved[...,2] = (saved[...,2] - 0.02) / (1 - 0.02)
                    #saved = cv2_lift_gain_gamma(saved, lift, gain, gamma)
                if self.n > 136:
                    # FIXME: the black bar keeps readjusting until frame 194!
                    # (the position is non-linear, it follows the scene background)
                    # But this will do for now.
                    dt = min(1.0, (self.n - 136) / (171 - 136))
                    src[:,:int(rect_x+rect_w*dt*bar_right)] = (0, 0, 0)
                if self.n > 197:
                    dt = min(1.0, (self.n - 197) / (222 - 197))
                    dt = 1.0 - pow(1.0 - dt, 2) # smooth transition
                    cv2_blend(src, saved, rect_x, int((rect_y-display_h)*(1-dt)))

            # Effet spéciau minable 3
            if 'cheesy-3' in transforms:
                # FIXME: we should really tint the midtones
                tint = (0.06, 0.04, -0.015)
                bar_left, bar_right = 0.400, 0.415
                # Transition happens between 52 and 77
                if self.n < 77:
                    dt = min(1.0, (77 - self.n) / (77 - 52))
                    bar_w = int(rect_w*(bar_right-bar_left))
                    bar_x = rect_x + int(rect_w*bar_right*dt) - bar_w
                    saved = src[:,rect_x:bar_x]
                    #saved[...] = cv2_tint_midtones(saved, (100, 80, 0))
                    saved[...] = cv2_tint_dark(saved, tint[::-1])
                    t = saved[...,0]
                    saved[...,0] = t * t * (3 - 2 * t)
                    saved[...,0] = t * t * (3 - 2 * t)
                    saved[...,1] = (saved[...,1] - 0.04) / (1 - 0.04)
                    saved[...,2] = (saved[...,2] - 0.01) / (1 - 0.01)
                    #saved[...] = cv2_lift_gain_gamma(saved, None, None, (0.9, 0.8, 0.7))
                    src[:,max(0,bar_x):max(0,bar_x+bar_w)] = (0, 0, 0)

            # Other transforms
            for t in transforms:
                match t:
                    case 'hflip': pass
                    case 'cheesy-1': pass
                    case 'cheesy-2': pass
                    case 'cheesy-3': pass
                    case 'woodpanel': pass
                    case _: errors.append(f'invalid transform "{t}"')
                fxinfo.append(f'Transform: {t}')

            # Apply scaling to the source image, it's now time to get the good pixels
            if scale_x > 10 or scale_y > 10:
                raise Exception('insane scaling, aborting')
            target_w, target_h = int(src.shape[1] * scale_x), int(src.shape[0] * scale_y)
            if rotate != 0.0:
                m_rot = cv2.getRotationMatrix2D((src.shape[1] / 2, src.shape[0] / 2), -rotate, 1.0)
                # FIXME: we could do this in one go!
                src = cv2.warpAffine(src, m_rot, (src.shape[1], src.shape[0]))
                src = cv2.resize(src, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
            elif scale_x != 1.0 or scale_y != 1.0:
                if self.config.target_keystone == (0, 0):
                    src = cv2.resize(src, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
                elif 'cheesy-1' in transforms:
                    # FIXME: keystone correction is wrong when blit_x and blit_y are != 0
                    src = cv2.resize(src, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
                else:
                    k_l,  k_r = self.config.target_keystone
                    pts1 = np.float32([[final_x * src.shape[1] / target_w, final_y * src.shape[0] / target_h],
                                       [(final_x + w) * src.shape[1] / target_w, final_y * src.shape[0] / target_h],
                                       [final_x * src.shape[1] / target_w, (final_y + final_h) * src.shape[0] / target_h],
                                       [(final_x + w) * src.shape[1] / target_w, (final_y + final_h) * src.shape[0] / target_h]])
                    pts2 = np.float32([[final_x, final_y],
                                       [final_x + final_w, final_y],
                                       [final_x + k_l * final_w, final_y + final_h],
                                       [final_x + final_w - k_r * final_w, final_y + final_h]])
                    mat = cv2.getPerspectiveTransform(pts1, pts2)
                    src = cv2.warpPerspective(src, mat, (target_w, target_h), flags=cv2.INTER_LANCZOS4)

            if self.config.verbose:
                print('  Scaled pick area:', final_x, final_y, final_w, final_h)

            if self.config.debug:
                if opacity != 1.0:
                    fxinfo.append(f'Opacity: {opacity:.2f}')

                # "Quality" is the density of source pixels in the target image, a rough
                # estimate of the number of pixels lost through scaling in both dimensions.
                quality = min(1, encoded_w / src.shape[1]) * min(1, encoded_h / src.shape[0])
                clipinfo.append(f'Quality: {100 * quality:.1f}%')

                # Add debug info etc.
                xthumb, ythumb = self.debug_x, self.debug_y + 10
                thumbscale = min(self.debug_tn_w / display_w, self.debug_tn_h / display_h)
                thumb = cv2.resize(src, (int(display_w * thumbscale), int(display_h * thumbscale)), interpolation=cv2.INTER_LANCZOS4)
                #if transform == 'hflip': thumb = cv2.flip(thumb, 1)
                cv2_blend(self.debug_image, cv2_to_srgb8(thumb[...,:3]), xthumb, ythumb)
                cv2.rectangle(self.debug_image, (xthumb-1, ythumb-1), (xthumb+thumb.shape[1], ythumb+thumb.shape[0]), YELLOW[::-1], 1)

                # FIXME: somewhere on the way we lost rect_ratio and/or the stretch parameters
                clip_x = xthumb + int(rect_x * thumbscale)
                clip_y = ythumb + int(rect_y * thumbscale)
                clip_x2 = xthumb + int((rect_x + rect_w) * thumbscale)
                clip_y2 = ythumb + int((rect_y + rect_h) * thumbscale)
                cv2.rectangle(self.debug_image, (clip_x - 1, clip_y - 1), (clip_x2, clip_y2), PURPLE[::-1], 2)

                self.debug_text(f'File: {Path(filename).name}', dx=self.debug_tn_w + 10)
                self.debug_text(f'Size: {encoded_w}x{encoded_h}', dx=self.debug_tn_w + 10)

            # Special effect: wavy deformation + zoom + motion blur
            # Still very WIP; but works rather well on 043887
            if wave != 0:
                # Apply wave; parameters are very guess-and-error
                freq = 1.5 * (1 + abs(wave) / 1000)
                shift = -0.1 * wave
                amplitude = min(0.15 * abs(wave), 20)
                #shift = -pow(0.1 * wave, 2)
                #amplitude = pow(0.1 * wave, 2)

                stride = np.arange(src.shape[1])
                for j in range(final_h):
                    dx = (0.5 + sin(6.28 * (freq * (j / final_h) + shift))) * amplitude * (0.6 * final_h / 100)
                    # Fast path XXX: doesn't work
                    #src[final_y+j,0:final_x-int(dx)] = src[final_y+j,int(dx):final_x]
                    # Slow path, must separate colour components
                    for channel in range(src.shape[2]):
                        tmp1 = np.interp(stride - dx, stride, src[final_y+j,:,channel], left=0, right=0)
                        src[final_y+j,:,channel] = tmp1

                # Apply blur; could be a separate effect; cap at 4%
                blur = min(4, abs(wave) * 0.25)

                # Box blur
                ksize = int(blur * final_h / 100)
                #ksize = int(blur * 2 * final_h / 100)
                if ksize > 1:
                    src = cv2.blur(src, (ksize, ksize))

                # Gaussian blur
                ksize = 1 + 2 * int(blur * final_h / 100)
                src = cv2.GaussianBlur(src, (ksize, ksize), 0)
                #src = cv2.GaussianBlur(src, (ksize, ksize), 0)

                fxinfo.append(f'Wave: f={freq:.2f} s={shift:.2f} a={amplitude:.2f}')
                fxinfo.append(f'Blur: {blur:.2f}%')

            if self.config.debug:
                for e in clipinfo:
                    self.debug_text(e, dx=self.debug_tn_w + 10, color=WHITE)
                if e := c.get('todo'):
                    todo.append(e)
                for e in todo:
                    self.debug_text(f'Todo: {e}', dx=self.debug_tn_w + 10, color=RED)
                for e in fxinfo:
                    self.debug_text(e, dx=self.debug_tn_w + 10, color=YELLOW)
                self.debug_y = max(self.debug_y, ythumb + thumb.shape[0] + 20)

            if 'woodpanel' in transforms:
                # Do not append our image to the clips, but blend it with the previous pushed clip
                cv2_blend(clips[-1][0], src[final_y:final_y+final_h,final_x:final_x+final_w], 0, 0)
            else:
                clips.append((src[final_y:final_y+final_h,final_x:final_x+final_w], blit_x, blit_y, opacity))

        for e in errors:
            print(f'{self.segment.start:06d}: [{self.n}/{self.segment.count}: {e}')

        # Perform composition
        self.target_image = np.zeros((self.config.target_size[1], self.config.target_size[0], 3), float)

        # If more than one image has opacity != 1.0, it is actually a blend
        # for cross-fade, so we will want to normalise it.
        total_opacity = 1.0
        if sum(1 for e in clips if e[3] not in [0.0, 1.0]) >= 2:
            total_opacity = sum(np.clip(e[3], 0.0, 1.0) for e in clips)

        for image, x, y, opacity in clips:
            if total_opacity > 0.0:
                opacity /= total_opacity
            if opacity != 1.0:
                # FIXME: do this in linear colorspace one day?
                opacity = pow(opacity, 1.0)
            if opacity > 0.0:
                cv2_blend(self.target_image, image, x, y, opacity)

        if self.config.debug:
            self.debug_text(f'Total opacity: {total_opacity} ({' '.join(f'{t[3]:.3f}' for t in clips)})', color=YELLOW)

            if e := self.segment.desc.get('todo'):
                self.debug_text(f'Todo: {e}', color=RED)

            for e in errors:
               self.debug_text(f'Error: {e}', color=RED)

            # Blit final image to debug canvas
            if self.config.target_size != self.config.media_size:
                x, y = self.debug_media.x, self.debug_media.y
                cv2.rectangle(self.debug_image, (x-1, y-1), (x+self.debug_media.w, y+self.debug_media.h), YELLOW[::-1], 1)

            x, y = self.debug_movie.x, self.debug_movie.y
            cv2_blend(self.debug_image, cv2_to_srgb8(cv2.resize(self.target_image, (self.debug_movie.w, self.debug_movie.h), interpolation=cv2.INTER_LANCZOS4)), x, y)
            cv2.rectangle(self.debug_image, (x-1, y-1), (x+self.debug_movie.w, y+self.debug_movie.h), PURPLE[::-1], 2)

#            x, y = (CANVAS_WIDTH - WIDTH) // 2, (CANVAS_HEIGHT * 3 // 2 - HEIGHT) // 2
#            x2, y2 = x + WIDTH, y + HEIGHT
#
#            # Darken clipped area
#            self.debug_image[0:CANVAS_HEIGHT, 0:x] //= 3
#            self.debug_image[0:CANVAS_HEIGHT, x2:CANVAS_WIDTH] //= 3
#            self.debug_image[0:y, 0:CANVAS_WIDTH] //= 3
#            self.debug_image[y2:CANVAS_HEIGHT, 0:CANVAS_WIDTH] //= 3
#
#            # Draw border for destination frame
#            cv2.rectangle(self.debug_image, (x-2, y-2), (x2+1, y2+1), RED, 4)


    def save(self):
        # FIXME: handle gamma, maybe HDR etc.
        media_image = np.zeros((self.config.media_size[1], self.config.media_size[0], 3), float)

        cv2_blend(media_image, self.target_image, (self.config.media_size[0] - self.config.target_size[0]) // 2, (self.config.media_size[1] - self.config.target_size[1]) // 2)

        if self.output_file.name.endswith('.j2c'):

            ## Convert to normalised RGB 0..1
            #rgb = np.clip(media_image[...,2::-1] / 255.0, 0.0, 255.0)
            ## Inverse sRGB transfer function (maybe we should have done that before)
            #linear = np.where(rgb <= 0.04045,
            #                  rgb / 12.92,
            #                  ((rgb + 0.055) / 1.055) ** 2.4)
            #SRGB_TO_XYZ = np.array(
            #    [[0.4124564, 0.3575761, 0.1804375],
            #     [0.2126729, 0.7151522, 0.0721750],
            #     [0.0193339, 0.1191920, 0.9503041]],
            #    dtype=np.float32
            #)
            ## Linear RGB to CIE XYZ
            # xyz = linear @ SRGB_TO_XYZ.T

            # Convert BT.709 to CIE XYZ (D65)
            BT709_XYZ = np.array([[0.41239080, 0.35758434, 0.18048079],
                                  [0.21263901, 0.71516868, 0.07219232],
                                  [0.01933082, 0.11919478, 0.95053215]], dtype=media_image.dtype)
            xyz = media_image[...,::-1] @ BT709_XYZ.T

            # Scale to DCI white peak (48 cd/m^2 nominal vs 52.37 cd/m^2 max container)
            xyz = np.clip(xyz * (48.0 / 52.37), 0.0, 1.0)
            # Apply DCI 2.6 gamma
            gamma = xyz ** (1.0 / 2.6)
            # Quantise to 12 bits
            xyz12b = np.round(gamma * 4095.0).astype(np.uint16)
            # Compute cratios, because apparently glymur may overshoot the cinema4k/cinema2k size limit.
            #bits_per_image = prod(xyz12b.shape) * 12
            #max_bits_per_image = (250 * 1000 * 1000) / 24
            #cratio = ceil(bits_per_image / max_bits_per_image * 10) / 10

            # XXX: override glymur behaviour, because it tends to overshoot the
            # DCP constraints by a few bytes even with cinema2k=24. Also, people say
            # that using DCP-o-matic they'd avoid bitrates over 200-210... Go for 220!
            max_bytes_per_image = 220 * 1000 * 1000 // 8 // 24
            glymur.core.OPJ_CINEMA_24_CS = max_bytes_per_image
            glymur.core.OPJ_CINEMA_24_COMP = 980000

            if xyz12b.shape[1] == 4096:
                glymur.Jp2k(self.output_file, data=xyz12b, cinema4k=True)
            elif xyz12b.shape[1] in (1998, 2048):
                glymur.Jp2k(self.output_file, data=xyz12b, cinema2k=24)
            else:
                raise ValueError(f'Can only save 2K or 4K scope images, not {xyz12b.shape}')

        elif self.output_file.name.endswith('.jpeg'):
            # FIXME: blue-noise dithering on separate colour layers would be better
            #dither = cv2_dither_matrix(self.config.media_size[0], self.config.media_size[1])
            #cv2.imwrite(self.output_file, (media_image * 255 + dither[...,np.newaxis]).clip(0, 255).astype(np.uint8))

            cv2.imwrite(self.output_file, cv2_to_srgb8(media_image), [cv2.IMWRITE_JPEG_QUALITY, 95])

        if self.config.debug:
            cv2.imwrite(self.debug_file, self.debug_image)
            if self.n == self.segment.count // 2:
                cv2.imwrite(self.config.debug_root / 'debug' / f'{self.segment.start:06d}.jpeg', self.debug_image)


    def load_image(self, movie_name, segment_name, offset):

        srcglob = f'{movie_name}/{segment_name}/*{int(segment_name, 10)+offset:06d}.*'
        for rootdir in SEARCH_ROOTS:
            m = glob.glob(f'{rootdir}/{srcglob}')
            if m and Path(m[0]).is_file():
                file = m[0]
                break
        else:
            return None, None

        # Load image and normalise its pixels
        img = cv2.imread(m[0], cv2.IMREAD_UNCHANGED)
        normalised = img.astype(np.float32) / np.iinfo(img.dtype).max

        # If the image uses 16 bits, we know it's already in a nice linear BT.709 scale
        if img.dtype == np.uint16:
            return normalised, m[0]

        # If 'best***.jpeg', it's probably a JPEG we stored in full 0-255 scale with BT.709 gamma
        if 'jpeg-best' in m[0]:
            return np.where(normalised < 0.081,
                            normalised / 4.5,
                            np.power((normalised + 0.0999) / 1.0999, 1.0 / 0.45)), m[0]

        # Otherwise, well, we don't really know... do some gamma correct, too
        return np.power(normalised, 2.4), m[0]


@click.command()
@click.option(      '--project',   default='', help='Project name.')
@click.option('-f', '--force',     is_flag=True, default=False)
@click.option('-n', '--dry-run',   is_flag=True, default=False)
@click.option('-d', '--debug',     is_flag=True, default=False, help='Generate images for debugging.')
@click.option('-v', '--verbose',   is_flag=True, default=False, help='Verbose output.')
@click.option(      '--id',        default='', help='Only render frames from this segment (comma-separated).')
@click.option(      '--chapter',   default='', help='Only render frames from this chapter (comma-separated).')
@click.option('-m', '--movie',     default='', help='Only render frames from this movie (comma-separated, partial match OK).')
@click.option(      '--property',  default='', help='Only render frames with this clip property (comma-separated).')
@click.option('-c', '--container', type=click.Choice(list(CONTAINERS.keys())), default='bluray', help='Set the container image size.')
@click.option('--1920',    'container', flag_value='1920',    help='Alias for --container=1920')
@click.option('--bluray',  'container', flag_value='bluray',  help='Alias for --container=bluray')
@click.option('--2kscope', 'container', flag_value='2kscope', help='Alias for --container=2kscope')
@click.option('--4kscope', 'container', flag_value='4kscope', help='Alias for --container=4kscope')
@click.option('--ratio', default='2.10', help='Image aspect ratio: 2.10, 4:3, 16:9... (default 2.10)')
@click.option('--keystone', default=(0, 0), type=(float, float), help='Keystone parameters to apply to the bottom of the image')
def render(project: str, force: bool, dry_run: bool, debug: bool, verbose: bool,
           id: str, chapter: str, movie: str, property: str,
           container: str, ratio: str, keystone: tuple[float, float]):

    """ Render movie frames. """
    config = RenderConfig(project=project,
                          force=force,
                          debug=debug,
                          verbose=verbose,
                          dry_run=dry_run,
                          container=container,
                          ratio=ratio,
                          keystone=keystone)

    r = Renderer(config, max_workers=6)

    for c in r.chapters:

        if chapter and not any(x in c['id'] for x in chapter.split(',')):
            continue

        for d in c['segments']:

          s = Segment(config, presets=r.presets, subs=r.subs, chapter=c, desc=d)

          # Early checks for requirements so we can skip whole segments
          if movie and not s.has_movie(movie):
              continue
          if property and not s.has_property(property):
              continue
          if id and s.id not in id.split(','):
              continue

          s.render_all(r)


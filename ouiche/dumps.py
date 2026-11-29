#!/usr/bin/env python

import click
import click_log
import cv2
import logging
import numpy as np
import re
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)
click_log.basic_config(logger)

class DumpDir():
    def __init__(self, directory):
        self.dir = Path(directory or '.')
        self.files = [*sorted(f for f in self._pathlib_glob(self.dir / '*') if f.is_file())]
        if len(self.files) == 0:
            raise click.ClickException(f"Directory `{self.dir}' contains no files")

        self._pattern = re.compile('^(.*[^0-9])([0-9]{3,})([^0-9].*)$')
        self.offset, m = next((n, m) for n, m in enumerate(self._pattern.match(f.name) for f in self.files) if m)
        if not m:
            raise click.ClickException(f"At least one file in `{self.dir}' must be numbered")

        self.prefix = m.group(1)
        self.start = int(m.group(2), 10) - self.offset
        self.digits = len(m.group(2))
        self.suffix = m.group(3)
        self.pattern = f'{self.prefix}%0{self.digits}d{self.suffix}'


    def enumerate_files(self):
        return ((n, *t) for n, t in enumerate((f, bool(self._pattern.match(f.name))) for f in self.files))


    @staticmethod
    def _pathlib_glob(pattern: Path):
        from glob import glob
        for f in map(Path, glob(str(pattern))):
            yield f



@click.command()
@click.argument('directory', nargs=1, required=False,
                type=click.Path(exists=True, file_okay=False, dir_okay=True),
                help='Dump directory to play')
@click_log.simple_verbosity_option(logger)
def play(directory: str):

    dumpdir = DumpDir(directory)

    count = len(dumpdir.files)
    for n, f, ok in dumpdir.enumerate_files():
        expected = f'{dumpdir.prefix}{dumpdir.start+n:0{dumpdir.digits}d}{dumpdir.suffix}'
        if f.name != expected:
            # FIXME: we could fill in the gaps by specifying multiple -i flags to ffplay
            logger.warn(f'Expected file {expected}, but found {f.name}. Will play only {n} frames instead of {count}.')
            count = n
            break

    p = subprocess.Popen([*(f'ffplay -start_number {dumpdir.start} -i').split(' '),
                          dumpdir.dir / dumpdir.pattern,
                          '-window_title', f'ouiche play {dumpdir.dir} ({count} frames)'], 
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         bufsize=1, text=True)
    errors = []
    for l in p.stderr:
        #errors.append(l.strip())
        pass
    p.wait()
    #if True or p.returncode != 0:
    #    print('Error playing frames!')
    #    print('\n'.join(errors))


@click.command()
@click.option('-t', '--threshold', default=0.0, help='Threshold value for absolute error for --delete')
@click.option('-r', '--rename',    is_flag=True, default=False, help='Renumber files along decimation')
@click.option('-f', '--force',     is_flag=True, default=False, help='Force renaming even if files are badly named')
@click.option('-d', '--delete',    is_flag=True, default=False, help='Delete duplicate frames')
@click.option('-c', '--compare',   is_flag=True, default=False, help='Compare consecutive frames')
@click.argument('directory', nargs=1, required=False,
                type=click.Path(exists=True, file_okay=False, dir_okay=True),
                help='Dump directory to analyse')
@click_log.simple_verbosity_option(logger)
def sequence(directory: str, threshold: float, rename: bool, force: bool, delete: bool, compare: bool):

    dumpdir = DumpDir(directory)

    if len(dumpdir.files) <= 1:
        raise click.ClickException(f'{dumpdir.dir.name} must contain at least 2 files')

    #    raise click.BadParameter(f'{files[0]} does not contain an index number')

    start = dumpdir.start

    logger.info(f"Analysing {len(dumpdir.files)} files in `{dumpdir.dir.name}'")
    if rename:
        logger.info(f'Renumbering to {dumpdir.pattern}, starting at {start:0{dumpdir.digits}d}')

    deleted, renamed = 0, 0

    prev_f, prev_p = None, None
    for n, f, ok in dumpdir.enumerate_files():
        if not ok and not force:
            raise click.ClickException(f'File {f} does not follow {dumpdir.pattern} pattern')

        if compare or delete:
            dup = False
            p = cv2.imread(f).astype(float)
            if prev_p is not None:
                delta = np.abs(p - prev_p)
                dmax = np.max(delta)
                dcount = np.count_nonzero(delta) if dmax > 0.0 else 0
                if dmax <= threshold:
                    logger.info(f'Dup! {f} (prev={prev_f}, max={dmax}, count={dcount}, avg={np.average(delta):.3f})')
                    if delete:
                        f.unlink()
                        deleted += 1
                    dup = True
                else:
                    logger.info(f'     {f} (prev={prev_f}, max={dmax}, count={dcount}, avg={np.average(delta):.3f})')

        if rename and not (delete and dup):
            expected = Path(directory) / f'{dumpdir.prefix}{start:0{dumpdir.digits}d}{dumpdir.suffix}'
            if expected != f:
                if expected.exists():
                    raise click.BadParameter(f'{f} cannot be renamed to {expected.name} because it already exists')
                logger.info(f'Renaming: {f} -> {expected}')
                f.rename(expected)
                renamed += 1

        if (compare or delete) and not dup:
            prev_f, prev_p = f, p
        if not (delete and dup):
            start += 1

    logger.info(f'Deleted {deleted} files, renamed {renamed} files')

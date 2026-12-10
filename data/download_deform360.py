#!/usr/bin/env python3
"""Download selected object classes from brownu/deform360_processed.

The repo is laid out as
    processed/<NNN-class-name>/episode_<k>/<file>
with ~186 classes x ~10 episodes. One episode is ~2.7 GB, of which
cameras.tar (~1.5 GB) and splatfacto.tar (~1.2 GB) are nearly all of it, so
selecting classes alone is usually not enough -- see --kinds / --light.

Examples
    # what classes exist (animal guesses flagged)
    python data/download_deform360.py --list

    # size of the built-in animal set before committing to it
    python data/download_deform360.py --preset animals --dry-run

    # the real thing: every animal class, all files
    python data/download_deform360.py --preset animals

    # point clouds + metadata + cameras only, for every animal class
    python data/download_deform360.py --preset animals --geometry

    # just dog + cat + bear, first 3 episodes, no giant tars
    python data/download_deform360.py --classes dog,cat,bear --max-episodes 3 --light

    # metadata.json + split.json only, every class (~6 MB), to fill in an
    # earlier pcd-only pull
    python data/download_deform360.py --all-classes --kinds sidecar
"""

import argparse
import fnmatch
import os
import re
import sys
import tarfile

REPO_ID = "brownu/deform360_processed"
REPO_TYPE = "dataset"
ROOT = "processed"
DEFAULT_DEST = "PATH TO DEFAULT FOLDER"
DEFAULT_CACHE = "PATH TO DEFAULT HF CACHE FOLDER"

# Classes that are animals/creatures. Selectors, matched against the repo
# listing at run time, so a repo update that renames a dir surfaces as a
# warning rather than a silent miss.
ANIMALS = [
    "043-dog", "045-cat", "088-snake", "090-sloth", "092-squirrel",
    "096-octopus", "125-rabbit", "126-jellyfish", "131-animal-toy",
    "146-frog", "163-bear", "164-sheep", "168-cat-big", "170-spider",
    "171-penguin", "187-white-bear", "189-bear-big",
]
# Animal-shaped or animal-derived, but judgement calls -- opt in explicitly.
ANIMALS_EXTRA = [
    "052-rubber-duck", "006-fur", "007-feather", "100-puppet",
    "145-rubber-toy", "186-monster",
]

PRESETS = {
    "animals": ANIMALS,
    "animals-extended": ANIMALS + ANIMALS_EXTRA,
}

# Per-episode file kinds, so you can take the cheap ones only.
KINDS = {
    "sidecar":   ["metadata.json", "split.json"],   # a few KB/episode
    "meta":      ["metadata.json", "split.json", "metric_params_refined_undistorted.txt"],
    "pcd":       ["pcd_clean.tar", "start_obj_pcd.ply", "visual_hull_simple_full.ply"],
    "pcd_tar":   ["pcd_clean.tar"],    # per-frame points + flows alone, no .ply
    "robot":     ["robot/*"],
    "video":     ["render_4dgs.mp4", "tactile.mp4", "tracking_video.mp4"],
    "cameras":   ["cameras.tar"],      # ~1.5 GB/episode
    "splatfacto": ["splatfacto.tar"],  # ~1.2 GB/episode
}
LIGHT_KINDS = ["meta", "pcd", "robot", "video"]   # everything but the two big tars
GEOM_KINDS = ["meta", "pcd", "cameras"]           # point clouds + metadata + cameras

# metadata.json + split.json are ~3.6 KB per episode but carry the train/val
# split and the capture parameters, so a selection without them is hard to
# train on. They ride along with any --kinds/--light/--geometry pull unless
# --no-sidecars says otherwise; an unfiltered run already includes them.
SIDECARS = KINDS["sidecar"]

ANIMAL_HINT = re.compile(
    r"(dog|cat|bear|sheep|frog|spider|penguin|rabbit|snake|sloth|squirrel"
    r"|octopus|jellyfish|animal|duck|fur|feather|monster|puppet)")


def human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n:.0f} B"
        n /= 1024


def list_classes(api):
    """Top-level class directory names under processed/."""
    names = [os.path.basename(e.path)
             for e in api.list_repo_tree(REPO_ID, path_in_repo=ROOT,
                                         repo_type=REPO_TYPE, recursive=False)
             if e.__class__.__name__ == "RepoFolder"]
    return sorted(names)


def resolve(selectors, classes, exact=False):
    """Map user selectors onto real class dirs.

    A selector matches by full dir name ('043-dog'), by numeric id ('43',
    '043'), or -- unless --exact -- by substring of the name ('cat' picks
    045-cat and 168-cat-big).
    """
    by_name = {c: c for c in classes}
    by_id = {}
    for c in classes:
        m = re.match(r"^(\d+)-", c)
        if m:
            by_id.setdefault(str(int(m.group(1))), []).append(c)

    chosen, missing = [], []
    for sel in selectors:
        s = sel.strip().lower()
        if not s:
            continue
        hits = []
        if s in by_name:
            hits = [by_name[s]]
        elif s.lstrip("0").isdigit() and s.lstrip("0") in by_id:
            hits = by_id[s.lstrip("0")]
        elif not exact:
            hits = [c for c in classes if s in c.lower()]
        if hits:
            chosen.extend(hits)
        else:
            missing.append(sel)
    # stable de-dup
    seen, out = set(), []
    for c in chosen:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out, missing


def episode_of(path):
    m = re.search(r"/episode_(\d+)/", path)
    return int(m.group(1)) if m else -1


def file_ok(path, globs):
    if globs is None:
        return True
    rel = path.split("/", 3)[-1]          # strip processed/<cls>/episode_k/
    return any(fnmatch.fnmatch(rel, g) for g in globs)


def parse_episodes(spec):
    """Explicit indices: '0' -> {0};  '0,2,5' -> those;  '2-4' -> {2,3,4}.

    Always indices, never a count -- use --max-episodes for "the first N",
    so that '--episodes 0' unambiguously means episode_0.
    """
    if spec is None:
        return None
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return out


def already_extracted(dest, rel):
    """True if rel's tar is gone but its extracted dir is there and non-empty.

    That is the state --delete-tars leaves behind, and without this check
    snapshot_download would re-fetch every deleted tar on the next run. A tar
    still on disk is left to extract_tars, whose count check is stricter.
    """
    if not rel.endswith(".tar"):
        return False
    full = os.path.join(dest, rel)
    stem = full[:-4]
    return (not os.path.exists(full) and os.path.isdir(stem)
            and any(os.scandir(stem)))


def extract_tars(dest, rel_paths, delete=False):
    """Untar each downloaded *.tar in place, into a dir named after it.

    processed/<cls>/episode_k/pcd_clean.tar -> processed/<cls>/episode_k/pcd_clean/
    Skips a tar whose dir already holds as many files as the tar lists, so a
    re-run is cheap and an interrupted run resumes.
    """
    tars = [r for r in rel_paths if r.endswith(".tar")]
    done = skipped = failed = 0
    for i, rel in enumerate(tars, 1):
        src = os.path.join(dest, rel)
        if not os.path.exists(src):
            continue
        out = os.path.dirname(src)
        stem = os.path.join(out, os.path.basename(src)[:-4])
        try:
            with tarfile.open(src) as t:
                members = [m for m in t.getmembers() if m.isfile()]
                have = (len([f for f in os.listdir(stem)]) if os.path.isdir(stem) else 0)
                if have >= len(members):
                    skipped += 1
                else:
                    # filter="data" refuses absolute paths, .. and devices
                    t.extractall(out, members=members, filter="data")
                    done += 1
        except Exception as e:
            print(f"  ! {rel}: {e}", file=sys.stderr)
            failed += 1
            continue
        if delete:
            os.remove(src)
        if i % 50 == 0 or i == len(tars):
            print(f"  extracted {i}/{len(tars)} "
                  f"({done} new, {skipped} already done, {failed} failed)")
    return done, skipped, failed


def main():
    p = argparse.ArgumentParser(
        description="Download selected classes of brownu/deform360_processed.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--classes", help="comma-separated selectors: dir name, "
                                     "numeric id, or substring (e.g. dog,cat,163)")
    p.add_argument("--preset", choices=sorted(PRESETS),
                   help="use a built-in class set instead of --classes")
    p.add_argument("--all-classes", action="store_true",
                   help="every class in the repo (186), instead of --classes/--preset")
    p.add_argument("--exact", action="store_true",
                   help="selectors must match a full class name or id, no substrings")
    p.add_argument("--episodes", help="episode indices to keep: '0', '0,2,5' "
                                      "or '2-4'. Default: all")
    p.add_argument("--max-episodes", type=int, metavar="N",
                   help="keep only the N lowest-numbered episodes of each class")
    p.add_argument("--kinds", help="comma-separated file kinds to keep: "
                                   + ",".join(KINDS) + ". Default: all")
    p.add_argument("--geometry", action="store_true",
                   help="shorthand for --kinds " + ",".join(GEOM_KINDS)
                        + " (point clouds, metadata, cameras; drops splatfacto.tar"
                          " and the preview videos)")
    p.add_argument("--light", action="store_true",
                   help="shorthand for --kinds " + ",".join(LIGHT_KINDS)
                        + " (drops cameras.tar + splatfacto.tar, ~97%% of the bytes)")
    p.add_argument("--no-sidecars", action="store_true",
                   help="do not auto-add " + " + ".join(SIDECARS)
                        + " to a --kinds/--light/--geometry selection")
    p.add_argument("--dest", default=DEFAULT_DEST, help="destination dir (default: %(default)s)")
    p.add_argument("--cache", default=DEFAULT_CACHE,
                   help="HF cache dir, kept off /projects (default: %(default)s)")
    p.add_argument("--workers", type=int, default=8, help="parallel downloads (default: %(default)s)")
    p.add_argument("--list", action="store_true", dest="do_list",
                   help="print every class in the repo and exit")
    p.add_argument("--dry-run", action="store_true",
                   help="resolve classes, total the bytes, download nothing")
    p.add_argument("--extract", action="store_true",
                   help="untar each downloaded .tar in place afterwards "
                        "(pcd_clean.tar -> pcd_clean/). Safe to re-run: already"
                        " extracted episodes are skipped, so it also works as a"
                        " standalone pass over an earlier download.")
    p.add_argument("--delete-tars", action="store_true",
                   help="with --extract, remove each .tar once extracted "
                        "(halves the disk footprint, costs a re-download)")
    args = p.parse_args()

    os.environ.setdefault("HF_HOME", args.cache)
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    classes = list_classes(api)

    if args.do_list:
        print(f"{len(classes)} classes in {REPO_ID}:")
        for c in classes:
            print(f"  {'*' if ANIMAL_HINT.search(c) else ' '} {c}")
        print("\n* = matches an animal keyword. Built-in presets:")
        for name, sel in PRESETS.items():
            print(f"  --preset {name:17s} {len(sel)} classes")
        return 0

    if not args.classes and not args.preset and not args.all_classes:
        p.error("give --classes, --preset or --all-classes "
                "(or --list to see what exists)")

    selectors = list(classes) if args.all_classes else []
    if args.preset:
        selectors += PRESETS[args.preset]
    if args.classes:
        selectors += args.classes.split(",")

    chosen, missing = resolve(selectors, classes, exact=args.exact)
    if missing:
        print(f"warning: no class matched: {', '.join(missing)}", file=sys.stderr)
    if not chosen:
        print("error: nothing selected", file=sys.stderr)
        return 1

    if args.light and args.geometry:
        p.error("--light and --geometry are mutually exclusive")
    kinds = (GEOM_KINDS if args.geometry else LIGHT_KINDS if args.light else
             [k.strip() for k in args.kinds.split(",")] if args.kinds else None)
    globs = None
    if kinds:
        bad = [k for k in kinds if k not in KINDS]
        if bad:
            print(f"error: unknown kind(s): {', '.join(bad)}", file=sys.stderr)
            return 1
        globs = [g for k in kinds for g in KINDS[k]]
        if not args.no_sidecars:
            globs += [g for g in SIDECARS if g not in globs]

    eps = parse_episodes(args.episodes)

    print(f"{len(chosen)} class(es): {', '.join(chosen)}")
    ep_desc = "all" if eps is None else str(sorted(eps))
    if args.max_episodes:
        ep_desc += f" (first {args.max_episodes} per class)"
    print(f"episodes: {ep_desc}   "
          f"kinds: {'all' if kinds is None else ','.join(kinds)}")
    print(f"dest: {args.dest}\n")

    # Walk the repo tree per class so we can both size the job and hand
    # snapshot_download an exact file list (no over-broad glob).
    wanted, total = [], 0
    for cls in chosen:
        hits = [e for e in api.list_repo_tree(REPO_ID, path_in_repo=f"{ROOT}/{cls}",
                                              repo_type=REPO_TYPE, recursive=True)
                if e.__class__.__name__ == "RepoFile" and file_ok(e.path, globs)
                and (eps is None or episode_of(e.path) in eps)]
        if args.max_episodes:
            keep = sorted({episode_of(e.path) for e in hits})[:args.max_episodes]
            hits = [e for e in hits if episode_of(e.path) in keep]
        n = len(hits)
        sz = sum(e.size or 0 for e in hits)
        wanted.extend(e.path for e in hits)
        total += sz
        print(f"  {cls:28s} {n:5d} files  {human(sz):>10s}")

    if args.extract:
        done = [w for w in wanted if already_extracted(args.dest, w)]
        if done:
            wanted = [w for w in wanted if w not in set(done)]
            print(f"\n  ({len(done)} already extracted, not re-downloading)")

    print(f"\n  {'TOTAL':28s} {len(wanted):5d} files  {human(total):>10s}")
    if not wanted:
        print("nothing matched the filters", file=sys.stderr)
        return 1
    if args.dry_run:
        print("\n(dry run -- nothing downloaded)")
        return 0

    os.makedirs(args.dest, exist_ok=True)
    if args.delete_tars and not args.extract:
        p.error("--delete-tars only makes sense with --extract")

    snapshot_download(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        local_dir=args.dest,
        allow_patterns=wanted,
        max_workers=args.workers,  # resumes automatically on re-run
    )

    if args.extract:
        n = len([w for w in wanted if w.endswith(".tar")])
        print(f"\nextracting {n} tar(s)...")
        done, skipped, failed = extract_tars(args.dest, wanted, args.delete_tars)
        print(f"  {done} extracted, {skipped} already done, {failed} failed")
        if failed:
            return 1

    print(f"\ndone -> {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

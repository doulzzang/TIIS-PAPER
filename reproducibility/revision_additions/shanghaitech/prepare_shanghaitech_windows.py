#!/usr/bin/env python3
"""Build 2 s + 4 s actor windows for ShanghaiTech from automatically tracked AlphaPose poses.

Mirrors prepare_chad_windows.py (same features, window rules and labels) with three changes:
  * input: STG-NF AlphaPose tracking JSON ({person_id: {frame: {keypoints[51], scores}}});
  * bounding boxes are derived from confident keypoints (no annotated boxes exist);
  * split: Zhong et al. weakly supervised split (anomalous videos in both train and test),
    with a class-stratified 15% validation holdout from train (seed 2026), as for CHAD.
Frame labels: STG-NF test_frame_mask for originally-test videos; zeros for original
training videos, which contain no anomalies.
"""
import argparse, json, random, re
from collections import Counter
from pathlib import Path
import numpy as np


def box_from_pose(kp, min_conf, pad):
    ok = kp[:, 2] >= min_conf
    if ok.sum() < 3:
        return None
    x0, y0 = kp[ok, 0].min(), kp[ok, 1].min()
    x1, y1 = kp[ok, 0].max(), kp[ok, 1].max()
    w, h = x1 - x0, y1 - y0
    x0 -= pad * w; y0 -= pad * h; w *= 1 + 2 * pad; h *= 1 + 2 * pad
    return np.array([x0, y0, max(w, 1.0), max(h, 1.0)], dtype=np.float32)


def person_features(frame_people, width, height):
    prepared, centers = {}, {}
    for pid, (bbox, pose) in frame_people.items():
        x, y, w, h = bbox
        box = np.array([x / width, y / height, w / width, h / height], dtype=np.float32)
        rel = pose.copy()
        rel[:, 0] = np.clip((pose[:, 0] - x) / w, -2.0, 3.0)
        rel[:, 1] = np.clip((pose[:, 1] - y) / h, -2.0, 3.0)
        rel[:, 2] = np.clip(pose[:, 2], 0.0, 1.0)
        prepared[pid] = (box, rel.reshape(-1))
        centers[pid] = np.array([box[0] + box[2] / 2, box[1] + box[3] / 2], dtype=np.float32)
    answer = {}
    ids = list(prepared)
    for pid in ids:
        box, pose = prepared[pid]
        pair = np.zeros(6, dtype=np.float32); nearest_id = ""
        others = [q for q in ids if q != pid]
        if others:
            nearest = min(others, key=lambda q: np.linalg.norm(centers[q] - centers[pid]))
            obox, _ = prepared[nearest]
            delta = centers[nearest] - centers[pid]
            pair[:] = [delta[0], delta[1], np.linalg.norm(delta), obox[2] - box[2], obox[3] - box[3], 1.0]
            nearest_id = nearest
        answer[pid] = (box, pose, pair, nearest_id)
    return answer


def load_video(zf, member, min_conf, pad):
    data = json.loads(zf.read(member))
    frames = {}
    for pid, seq in data.items():
        for fr, item in seq.items():
            kp = np.asarray(item["keypoints"], dtype=np.float32).reshape(17, 3)
            kp = np.nan_to_num(kp)
            b = box_from_pose(kp, min_conf, pad)
            if b is None:
                continue
            frames.setdefault(int(fr), {})[str(pid)] = (b, kp)
    return frames


def video_windows(name, split, frames, labels, args):
    step = max(1, round(args.fps / args.sample_fps))
    obs_n = round(args.observation_sec * args.sample_fps)
    future_frames = round(args.future_sec * args.fps)
    stride_samples = max(1, round(args.stride_sec * args.sample_fps))
    tracks = {}
    for frame in range(0, len(labels), step):
        people = person_features(frames.get(frame, {}), args.width, args.height)
        for pid, feature in people.items():
            tracks.setdefault(pid, []).append((frame, feature))
    rows = []
    for pid, sequence in tracks.items():
        for start in range(0, len(sequence) - obs_n + 1, stride_samples):
            window = sequence[start:start + obs_n]
            fr = np.array([item[0] for item in window])
            if np.max(np.diff(fr)) > step * args.max_gap_steps:
                continue
            end_frame = int(fr[-1])
            future_end = min(len(labels), end_frame + future_frames + 1)
            if future_end <= end_frame + 1:
                continue
            label = int(labels[end_frame + 1:future_end].max())
            feats, prev, pair_ids = [], None, []
            for _, (box, pose, pair, nearest_id) in window:
                motion = np.zeros(4, dtype=np.float32) if prev is None else box - prev
                feats.append(np.concatenate([box, motion, pose, pair])); prev = box
                if nearest_id: pair_ids.append(nearest_id)
            rep = Counter(pair_ids).most_common(1)[0][0] if pair_ids else ""
            rows.append((np.stack(feats), label, split, f"{name}|{pid}|{fr[0]}|{end_frame}",
                         name, pid, rep, int(fr[0]), end_frame))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-zip", required=True, help="STG-NF data.zip")
    p.add_argument("--train-list", required=True); p.add_argument("--test-list", required=True)
    p.add_argument("--output", default="shanghaitech_windows_2s_4s_pairid.npz")
    p.add_argument("--fps", type=float, default=24); p.add_argument("--sample-fps", type=float, default=10)
    p.add_argument("--observation-sec", type=float, default=2); p.add_argument("--future-sec", type=float, default=4)
    p.add_argument("--stride-sec", type=float, default=1)
    p.add_argument("--validation-ratio", type=float, default=.15); p.add_argument("--validation-seed", type=int, default=2026)
    p.add_argument("--width", type=float, default=856); p.add_argument("--height", type=float, default=480)
    p.add_argument("--max-gap-steps", type=int, default=2)
    p.add_argument("--min-conf", type=float, default=0.1); p.add_argument("--box-pad", type=float, default=0.1)
    p.add_argument("--part", type=int, default=0); p.add_argument("--nparts", type=int, default=1)
    args = p.parse_args()

    import zipfile, io
    zf = zipfile.ZipFile(args.data_zip)
    pose_files, masks = {}, {}
    for m in zf.namelist():
        if m.startswith("data/ShanghaiTech/pose/") and m.endswith("_alphapose_tracked_person.json"):
            pose_files[m.rsplit("/", 1)[1].replace("_alphapose_tracked_person.json", "")] = m
        elif m.startswith("data/ShanghaiTech/gt/test_frame_mask/") and m.endswith(".npy"):
            masks[m.rsplit("/", 1)[1][:-4]] = m
    train = [x.strip() for x in open(args.train_list).read().split()]
    test = [x.strip() for x in open(args.test_list).read().split()]
    is_ab = lambda n: re.fullmatch(r"\d{2}_\d{4}", n) is not None
    groups = {0: [n for n in train if not is_ab(n)], 1: [n for n in train if is_ab(n)]}
    rng = random.Random(args.validation_seed); tr, va = [], []
    for g in groups.values():
        g = sorted(g); rng.shuffle(g); k = max(1, round(len(g) * args.validation_ratio))
        va += g[:k]; tr += g[k:]
    plan = [(n, "train") for n in sorted(tr)] + [(n, "val") for n in sorted(va)] + [(n, "test") for n in sorted(test)]
    plan = plan[args.part::args.nparts]
    rows, missing = [], []
    for name, split in plan:
        if name not in pose_files:
            missing.append(name); continue
        frames = load_video(zf, pose_files[name], args.min_conf, args.box_pad)
        if name in masks:
            labels = np.load(io.BytesIO(zf.read(masks[name]))).astype(np.int8)
        else:
            labels = np.zeros((max(frames) + 1 if frames else 0), dtype=np.int8)
        rows += video_windows(name, split, frames, labels, args)
    print("missing pose files:", len(missing), missing[:5])
    x = np.nan_to_num(np.stack([r[0] for r in rows]).astype(np.float32))
    cols = ["bbox_x", "bbox_y", "bbox_w", "bbox_h", "d_bbox_x", "d_bbox_y", "d_bbox_w", "d_bbox_h"] + \
           [f"pose_{j}_{a}" for j in range(17) for a in ("x", "y", "c")] + \
           ["pair_dx", "pair_dy", "pair_dist", "pair_dw", "pair_dh", "pair_present"]
    out = dict(x=x, y=np.asarray([r[1] for r in rows], np.int8), split=np.asarray([r[2] for r in rows]),
               sample_id=np.asarray([r[3] for r in rows]), video_id=np.asarray([r[4] for r in rows]),
               actor_id=np.asarray([r[5] for r in rows]), pair_id=np.asarray([r[6] for r in rows]),
               start_frame=np.asarray([r[7] for r in rows], np.int32), end_frame=np.asarray([r[8] for r in rows], np.int32),
               feature_names=np.asarray(cols))
    np.savez_compressed(args.output, **out)
    for s in ("train", "val", "test"):
        m = out["split"] == s
        print(s, "videos", len({v for v, sp in zip(out["video_id"], out["split"]) if sp == s}),
              "windows", int(m.sum()), "positive", int(out["y"][m].sum()))


if __name__ == "__main__":
    main()

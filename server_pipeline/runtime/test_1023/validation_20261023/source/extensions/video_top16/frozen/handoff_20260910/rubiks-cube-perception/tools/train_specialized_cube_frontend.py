#!/usr/bin/env python3
"""Train A192 point heatmaps or L192 cube localization with explicit metrics."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.specialized_frontend import A192, L192, decode_points, focal_loss, gaussian_targets, offset_loss, parameter_count


def read_list(path: Path):
    return [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def image_label(path: str):
    return Path(path.replace("/images/", "/labels/").replace("\\images\\", "\\labels\\")).with_suffix(".txt")


def read_boxes(path: Path):
    output = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            f = line.split()
            if len(f) >= 5:
                output.append((int(float(f[0])), *map(float, f[1:5])))
    return output


def letterbox(image, size=192):
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    left, top = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = resized
    return out, scale, left, top


class PointDataset(Dataset):
    def __init__(self, list_path: Path, metadata_path: Path, augment=False, limit=None, collision_free=False, input_size=192):
        self.paths = read_list(list_path)
        if limit:
            selected = []
            for path in dict.fromkeys(self.paths):
                if collision_free:
                    boxes = read_boxes(image_label(path))
                    points = np.array([[x, y] for c, x, y, _, _ in boxes if c in (0, 1)], np.float32).reshape(-1, 2)
                    classes = np.array([c for c, *_ in boxes if c in (0, 1)], np.int64)
                    if gaussian_targets(points, classes, input_size // 2, 2)[3]:
                        continue
                selected.append(path)
                if len(selected) == limit:
                    break
            if len(selected) != limit:
                raise RuntimeError(f"only {len(selected)} eligible unique point images for limit={limit}")
            self.paths = selected
        rows = [json.loads(x) for x in metadata_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        self.metadata = {str(Path(r["image"])): r for r in rows}
        self.augment = augment
        self.input_size = input_size

    def __len__(self): return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        image = cv2.imread(path)
        if image is None: raise FileNotFoundError(path)
        boxes = read_boxes(image_label(path))
        points = np.array([[x, y] for c, x, y, _, _ in boxes if c in (0, 1)], np.float32).reshape(-1, 2)
        classes = np.array([c for c, *_ in boxes if c in (0, 1)], np.int64)
        if self.augment:
            scale = random.uniform(.9, 1.1); tx = random.uniform(-.1, .1) * self.input_size; ty = random.uniform(-.1, .1) * self.input_size
            half = self.input_size / 2
            matrix = np.array([[scale, 0, (1 - scale) * half + tx], [0, scale, (1 - scale) * half + ty]], np.float32)
            image = cv2.warpAffine(image, matrix, (self.input_size, self.input_size), borderValue=(114, 114, 114))
            if len(points):
                points = (points * self.input_size * scale + np.array([(1 - scale) * half + tx, (1 - scale) * half + ty])) / self.input_size
                keep = np.all((points >= 0) & (points < 1), axis=1); points, classes = points[keep], classes[keep]
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 0] = (hsv[..., 0] + random.uniform(-.015, .015) * 180) % 180
            hsv[..., 1] *= random.uniform(.3, 1.7); hsv[..., 2] *= random.uniform(.6, 1.4)
            image = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
        heat, offset, mask, collisions = gaussian_targets(points, classes, self.input_size // 2, 2)
        tensor = torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)).float() / 255
        meta = self.metadata[str(Path(path))]
        return tensor, heat, offset, mask, torch.tensor(collisions), path, float(meta["crop_side_original_px"]), points, classes


def point_collate(batch):
    fixed = [torch.stack([item[i] for item in batch]) for i in range(5)]
    return (*fixed, [x[5] for x in batch], torch.tensor([x[6] for x in batch]), [x[7] for x in batch], [x[8] for x in batch])


class LocatorDataset(Dataset):
    def __init__(self, list_path: Path, augment=False, limit=None):
        self.paths = read_list(list_path)
        if limit: self.paths = list(dict.fromkeys(self.paths))[:limit]
        self.augment = augment

    def __len__(self): return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]; image = cv2.imread(path)
        if image is None: raise FileNotFoundError(path)
        h0, w0 = image.shape[:2]; boxed, scale, left, top = letterbox(image)
        points, classes, sizes, gt_original = [], [], [], []
        for c, x, y, w, h in read_boxes(image_label(path)):
            if c != 0: continue
            points.append(((x * w0 * scale + left) / 192, (y * h0 * scale + top) / 192)); classes.append(0)
            sizes.append((w * w0 * scale / 192, h * h0 * scale / 192)); gt_original.append((x, y, w, h))
        points = np.asarray(points, np.float32).reshape(-1, 2); classes = np.asarray(classes, np.int64)
        heat, offset, mask, collisions = gaussian_targets(points, classes, 48, 1)
        size_target = torch.zeros(2, 48, 48)
        for point, wh in zip(points, sizes):
            ix, iy = min(47, int(point[0] * 48)), min(47, int(point[1] * 48))
            size_target[:, iy, ix] = torch.tensor(wh)
        tensor = torch.from_numpy(cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)).float() / 255
        return tensor, heat, offset, mask, size_target, torch.tensor(collisions), path, torch.tensor([w0, h0, scale, left, top]), gt_original


def locator_collate(batch):
    fixed = [torch.stack([item[i] for item in batch]) for i in range(6)]
    return (*fixed, [x[6] for x in batch], torch.stack([x[7] for x in batch]), [x[8] for x in batch])


def maximum_matches(gt, pred, threshold):
    adjacency = [[j for j, p in enumerate(pred) if np.linalg.norm(np.asarray(g) - np.asarray(p)) <= threshold] for g in gt]
    owner = {}
    def visit(i, seen):
        for j in adjacency[i]:
            if j in seen: continue
            seen.add(j)
            if j not in owner or visit(owner[j], seen): owner[j] = i; return True
        return False
    return sum(visit(i, set()) for i in range(len(gt)))


@torch.no_grad()
def evaluate_points(model, loader, device):
    model.eval(); thresholds = (.1, .2, .25, .3, .4, .5)
    totals = {t: {"combined": defaultdict(int), 0: defaultdict(int), 1: defaultdict(int)} for t in thresholds}
    for images, _, _, _, _, _, sides, gt_points, gt_classes in loader:
        heat, offset = model(images.to(device))
        for row in range(len(images)):
            for threshold in thresholds:
                decoded = decode_points(heat[row:row+1], offset[row:row+1], threshold)
                for class_id in (0, 1):
                    gt = [p * sides[row].item() for p, c in zip(gt_points[row], gt_classes[row]) if c == class_id]
                    pred = [np.array(x[:2]) * sides[row].item() for x in decoded[class_id]]
                    tp2, tp5 = maximum_matches(gt, pred, 2), maximum_matches(gt, pred, 5)
                    for key in (class_id, "combined"):
                        totals[threshold][key]["gt"] += len(gt); totals[threshold][key]["pred"] += len(pred)
                        totals[threshold][key]["tp2"] += tp2; totals[threshold][key]["tp5"] += tp5
    def summarize(x):
        gt, pred = x["gt"], x["pred"]
        return {"gt": gt, "pred": pred, "pck2": x["tp2"] / gt if gt else 1.0,
                "pck5": x["tp5"] / gt if gt else 1.0,
                "precision5": x["tp5"] / pred if pred else 0,
                "f1_5": 2 * x["tp5"] / (gt + pred) if gt + pred else 1.0}
    results = {}
    for threshold, groups in totals.items():
        results[str(threshold)] = {"combined": summarize(groups["combined"]),
                                   "by_class": {"center": summarize(groups[0]), "vertex": summarize(groups[1])}}
    best = max(results, key=lambda t: (results[t]["combined"]["f1_5"], results[t]["combined"]["pck5"], results[t]["combined"]["pck2"]))
    return {"best_threshold": float(best), "best": results[best]["combined"],
            "best_by_class": results[best]["by_class"], "thresholds": results}


@torch.no_grad()
def evaluate_locator(model, loader, device, threshold=.25):
    model.eval(); gt_count = pred_count = matched = 0
    for images, _, _, _, _, _, _, transforms, gt_rows in loader:
        heat, offset, size = model(images.to(device)); decoded = decode_points(heat, offset, threshold)
        for row, gt in enumerate(gt_rows):
            # decode_points is batch-one; evaluate each row explicitly for correctness
            peaks = decode_points(heat[row:row+1], offset[row:row+1], threshold)[0]
            candidates = []
            for x, y, score in peaks:
                ix, iy = min(47, int(x * 48)), min(47, int(y * 48))
                wh = torch.nn.functional.softplus(size[row, :, iy, ix]).cpu().numpy()
                candidates.append((x, y, float(wh[0]), float(wh[1]), score))
            gt_count += len(gt); pred_count += len(candidates)
            edges = []
            for i, a in enumerate(gt):
                ax0, ay0, ax1, ay1 = a[0]-a[2]/2, a[1]-a[3]/2, a[0]+a[2]/2, a[1]+a[3]/2
                for j, b in enumerate(candidates):
                    # candidate is normalized in letterboxed input; GT transform to same coordinates
                    w0,h0,scale,left,top = transforms[row].tolist()
                    bx=(b[0]*192-left)/(w0*scale); by=(b[1]*192-top)/(h0*scale); bw=b[2]*192/(w0*scale); bh=b[3]*192/(h0*scale)
                    bx0,by0,bx1,by1=bx-bw/2,by-bh/2,bx+bw/2,by+bh/2
                    inter=max(0,min(ax1,bx1)-max(ax0,bx0))*max(0,min(ay1,by1)-max(ay0,by0))
                    union=a[2]*a[3]+bw*bh-inter; iou=inter/union if union else 0
                    if iou >= .5: edges.append((iou,i,j))
            used_i, used_j = set(), set()
            for _, i, j in sorted(edges, reverse=True):
                if i not in used_i and j not in used_j: used_i.add(i); used_j.add(j); matched += 1
    recall=matched/gt_count if gt_count else 1.0
    precision=matched/pred_count if pred_count else 0
    return {"gt":gt_count,"pred":pred_count,"matched_iou50":matched,"recall_iou50":recall,
            "precision_iou50":precision,"f1_iou50":2*matched/(gt_count+pred_count) if gt_count+pred_count else 1.0}


def save_checkpoint(path, model, optimizer, epoch, metrics, args):
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                "metrics": metrics, "args": vars(args)}, path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=("points","locator"),required=True); p.add_argument("--data-root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True); p.add_argument("--epochs",type=int,default=150); p.add_argument("--batch",type=int,default=128)
    p.add_argument("--workers",type=int,default=8); p.add_argument("--device",default="cuda:0"); p.add_argument("--seed",type=int,default=20260913)
    p.add_argument("--input-size",type=int,choices=(192,256),default=192)
    p.add_argument("--overfit32",action="store_true"); p.add_argument("--self-test",action="store_true"); p.add_argument("--execute",action="store_true")
    args=p.parse_args(); torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    model=A192() if args.task=="points" else L192(); params=parameter_count(model)
    if args.self_test:
        sample=torch.zeros(1,3,args.input_size,args.input_size); outputs=model(sample)
        expected=args.input_size//2 if args.task=="points" else 48
        assert outputs[0].shape[-2:]==(expected,expected)
        heat,off,mask,c=gaussian_targets(np.array([[.1,.2],[.7,.8]]),np.array([0,1]) if args.task=="points" else np.array([0,0]),outputs[0].shape[-1],outputs[0].shape[1])
        assert int(mask.sum())==2 and c==0
        if args.task == "points":
            pts=np.array([[.1234,.2345],[.6789,.7891]],np.float32); cls=np.array([0,1])
            target_h,target_o,_,_=gaussian_targets(pts,cls,expected,2)
            logits_h=torch.where(target_h.eq(1),torch.tensor(20.),torch.tensor(-20.)).unsqueeze(0)
            logits_o=torch.logit(target_o.clamp(1e-6,1-1e-6)).unsqueeze(0)
            decoded=decode_points(logits_h,logits_o,.5)
            error=max(np.linalg.norm(np.asarray(decoded[c][0][:2])-pts[c]) for c in (0,1))
            assert error < 1e-6, error
        else:
            pts=np.array([[.2345,.6789]],np.float32); cls=np.array([0])
            target_h,target_o,_,_=gaussian_targets(pts,cls,48,1)
            logits_h=torch.where(target_h.eq(1),torch.tensor(20.),torch.tensor(-20.)).unsqueeze(0)
            logits_o=torch.logit(target_o.clamp(1e-6,1-1e-6)).unsqueeze(0)
            decoded=decode_points(logits_h,logits_o,.5)[0][0]
            wh=torch.tensor([.3,.4]); size_logits=torch.log(torch.expm1(wh))
            assert np.linalg.norm(np.asarray(decoded[:2])-pts[0]) < 1e-6
            assert torch.allclose(torch.nn.functional.softplus(size_logits),wh,atol=1e-6)
        print(json.dumps({"status":"SELF_TEST_PASS","task":args.task,"parameters":params,"outputs":[list(x.shape) for x in outputs]})); return
    review={"status":"READY_NOT_EXECUTED","task":args.task,"parameters":params,"args":vars(args)}
    if not args.execute: print(json.dumps(review,default=str,indent=2)); return
    if args.output.exists(): p.error("output must be new")
    args.output.mkdir(parents=True); (args.output/"weights").mkdir()
    limit=32 if args.overfit32 else None
    if args.task=="points":
        train=PointDataset(args.data_root/"train.txt",args.data_root/"train_metadata.jsonl",not args.overfit32,limit,args.overfit32,args.input_size)
        val=PointDataset(args.data_root/("train.txt" if args.overfit32 else "val.txt"),args.data_root/("train_metadata.jsonl" if args.overfit32 else "val_metadata.jsonl"),False,limit,args.overfit32,args.input_size)
        collate=point_collate
    else:
        if args.input_size != 192: p.error("locator task is fixed at input-size 192")
        train=LocatorDataset(args.data_root/"train.txt",False,limit); val=LocatorDataset(args.data_root/("train.txt" if args.overfit32 else "val.txt"),False,limit); collate=locator_collate
    if args.overfit32:
        (args.output/"overfit_subset.json").write_text(json.dumps({"paths":train.paths},indent=2)+"\n",encoding="utf-8")
    train_loader=DataLoader(train,batch_size=args.batch,shuffle=True,num_workers=args.workers,pin_memory=True,collate_fn=collate,persistent_workers=args.workers>0)
    val_loader=DataLoader(val,batch_size=1,shuffle=False,num_workers=min(2,args.workers),collate_fn=collate)
    device=torch.device(args.device); model.to(device); optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs,eta_min=.00001); scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda")
    best_score=-1; stale=0; history=[]; start=time.time()
    for epoch in range(args.epochs):
        model.train(); sums=defaultdict(float); batches=0
        for batch in train_loader:
            images=batch[0].to(device,non_blocking=True); target_h=batch[1].to(device); target_o=batch[2].to(device); mask=batch[3].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda",enabled=device.type=="cuda"):
                outputs=model(images); loss_h=focal_loss(outputs[0],target_h); loss_o=offset_loss(outputs[1],target_o,mask); loss=loss_h+loss_o
                if args.task=="locator":
                    size_target=batch[4].to(device); expanded=mask[:, :, None].expand(-1,-1,2,-1,-1).reshape_as(outputs[2]); denom=expanded.sum().clamp(min=1)
                    loss_s=((torch.nn.functional.softplus(outputs[2])-size_target).abs()*expanded).sum()/denom; loss=loss+loss_s; sums["size"]+=float(loss_s)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update(); sums["loss"]+=float(loss); sums["heat"]+=float(loss_h); sums["offset"]+=float(loss_o); batches+=1
        scheduler.step(); metrics=evaluate_points(model,val_loader,device) if args.task=="points" else evaluate_locator(model,val_loader,device)
        score=metrics["best"]["f1_5"] if args.task=="points" else metrics["f1_iou50"]
        record={"epoch":epoch+1,"train":{k:v/batches for k,v in sums.items()},"lr":optimizer.param_groups[0]["lr"],"metrics":metrics,"seconds":time.time()-start}
        history.append(record); (args.output/"metrics.jsonl").open("a",encoding="utf-8").write(json.dumps(record)+"\n")
        if not args.overfit32 or (epoch + 1) % 100 == 0:
            save_checkpoint(args.output/"weights"/f"epoch{epoch+1}.pt",model,optimizer,epoch+1,metrics,args)
        if score>best_score: best_score=score; stale=0; save_checkpoint(args.output/"weights"/"best.pt",model,optimizer,epoch+1,metrics,args)
        else: stale+=1
        save_checkpoint(args.output/"weights"/"last.pt",model,optimizer,epoch+1,metrics,args)
        print(json.dumps(record),flush=True)
        if args.overfit32 and args.task == "points" and metrics["best"]["pck5"] >= .99 and metrics["best"]["pck2"] >= .95 \
                and all(v["pck5"] >= .99 for v in metrics["best_by_class"].values()):
            break
        if args.overfit32 and args.task == "locator" and metrics["recall_iou50"] >= .99 and metrics["precision_iou50"] >= .99:
            break
        if not args.overfit32 and stale>=20: break
    result={"status":"COMPLETED","task":args.task,"parameters":params,"epochs_completed":len(history),"best_score":best_score,"elapsed_seconds":time.time()-start}
    (args.output/"result.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8"); print(json.dumps(result),flush=True)

if __name__=="__main__": main()

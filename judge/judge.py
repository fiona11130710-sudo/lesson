import asyncio
import base64
import csv
import json
import os
import cv2
import numpy as np
from playwright.async_api import async_playwright

# 評分權重設定（總分 100 分）
WEIGHT_ACCURACY = 60.0   # F1-Score 準確率佔比
WEIGHT_SPEED = 25.0      # 推論速度 (FPS) 佔比
WEIGHT_STABILITY = 15.0  # 系統無報錯穩定度佔比
IOU_THRESHOLD = 0.50     # 判定偵測命中的重疊率門檻
TARGET_LATENCY_MS = 60.0 # 滿分速度基準 (60ms ≈ 16.6 FPS，超過則按比例扣分)

def compute_iou(boxA, boxB):
    xA = max(boxA["x1"], boxB["x1"])
    yA = max(boxA["y1"], boxB["y1"])
    xB = min(boxA["x2"], boxB["x2"])
    yB = min(boxA["y2"], boxB["y2"])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA["x2"] - boxA["x1"]) * (boxA["y2"] - boxA["y1"])
    boxBArea = (boxB["x2"] - boxB["x1"]) * (boxB["y2"] - boxB["y1"])
    return interArea / float(boxAArea + boxBArea - interArea + 1e-6)

def evaluate_predictions(pred_boxes, gt_boxes, iou_thresh=0.5):
    """計算單張畫面的 TP (命中), FP (誤報), FN (漏抓)"""
    if len(gt_boxes) == 0:
        return 0, len(pred_boxes), 0
    if len(pred_boxes) == 0:
        return 0, 0, len(gt_boxes)

    # 依信心度由高到低排序
    preds = sorted(pred_boxes, key=lambda x: x.get("score", 0), reverse=True)
    matched_gt = set()
    tp = 0
    fp = 0

    for p in preds:
        best_iou = 0
        best_gt_idx = -1
        for idx, g in enumerate(gt_boxes):
            if idx in matched_gt:
                continue
            iou = compute_iou(p, g)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = idx
        if best_iou >= iou_thresh and best_gt_idx != -1:
            tp += 1
            matched_gt.add(best_gt_idx)
        else:
            fp += 1

    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn

def load_test_samples(gt_path):
    """載入測試集（支援圖片檔與影片指定幀）"""
    with open(gt_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    samples = []
    base_dir = os.path.dirname(gt_path)

    for item in dataset["samples"]:
        media_path = os.path.join(base_dir, item["file"])
        if item["type"] == "image":
            with open(media_path, "rb") as img_f:
                b64 = base64.b64encode(img_f.read()).decode("utf-8")
            ext = os.path.splitext(media_path)[1].lower().replace(".", "")
            mime = "image/png" if ext == "png" else "image/jpeg"
            samples.append({
                "id": item["id"],
                "data_url": f"data:{mime};base64,{b64}",
                "gt_boxes": item["boxes"]
            })
        elif item["type"] == "video":
            cap = cv2.VideoCapture(media_path)
            for frame_info in item["frames"]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_info["frame_idx"])
                ret, frame = cap.read()
                if ret:
                    _, buf = cv2.imencode(".jpg", frame)
                    b64 = base64.b64encode(buf).decode("utf-8")
                    samples.append({
                        "id": f"{item['id']}_f{frame_info['frame_idx']}",
                        "data_url": f"data:image/jpeg;base64,{b64}",
                        "gt_boxes": frame_info["boxes"]
                    })
            cap.release()
    return samples

async def judge_team(browser, team_name, url, samples):
    print(f"\n🔍 正在評測隊伍：【{team_name}】 ({url})")
    context = await browser.new_context(viewport={"width": 1280, "height": 800})
    page = await context.new_page()

    console_errors = 0
    page.on("pageerror", lambda err: nonlocal_err())
    def nonlocal_err():
        nonlocal console_errors
        console_errors += 1

    try:
        await page.goto(url, wait_until="networkidle", timeout=30000)
        # 等待模型載入完成（最多等 25 秒）
        await page.wait_for_function("window.JUDGE_API && window.JUDGE_API.isReady() === true", timeout=25000)
    except Exception as e:
        print(f"❌ 【{team_name}】網頁或模型載入逾時/失敗: {e}")
        await context.close()
        return {
            "team": team_name, "url": url, "total_score": 0.0,
            "f1_score": 0.0, "avg_ms": 9999.0, "fps": 0.0, "status": "載入失敗"
        }

    # 先暖身推論一次（排除第一次 Wasm 編譯延遲）
    await page.evaluate("(img) => window.JUDGE_API.predictBase64(img)", samples[0]["data_url"])

    total_tp, total_fp, total_fn = 0, 0, 0
    latencies = []
    success_count = 0

    for sample in samples:
        try:
            res = await page.evaluate("(img) => window.JUDGE_API.predictBase64(img)", sample["data_url"])
            boxes = res.get("boxes", [])
            ms = float(res.get("latencyMs", 999.0))
            latencies.append(ms)

            tp, fp, fn = evaluate_predictions(boxes, sample["gt_boxes"], IOU_THRESHOLD)
            total_tp += tp
            total_fp += fp
            total_fn += fn
            success_count += 1
        except Exception as e:
            print(f"  ⚠️ 樣本 {sample['id']} 推論錯誤: {e}")

    await context.close()

    # 1. 計算 F1-Score 準確率得分 (0~60分)
    precision = total_tp / (total_tp + total_fp + 1e-6)
    recall = total_tp / (total_tp + total_fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    acc_score = f1 * WEIGHT_ACCURACY

    # 2. 計算推論速度得分 (0~25分)
    avg_ms = float(np.mean(latencies)) if latencies else 999.0
    fps = 1000.0 / max(avg_ms, 1.0)
    speed_ratio = min(1.0, TARGET_LATENCY_MS / max(avg_ms, 1.0))
    speed_score = speed_ratio * WEIGHT_SPEED

    # 3. 計算系統穩定度得分 (0~15分)
    pass_rate = success_count / max(len(samples), 1)
    penalty = min(5.0, console_errors * 1.5)
    stab_score = max(0.0, pass_rate * WEIGHT_STABILITY - penalty)

    total_score = round(acc_score + speed_score + stab_score, 2)
    print(f"✅ 【{team_name}】總分: {total_score} | F1: {f1:.3f} | 平均耗時: {avg_ms:.1f}ms ({fps:.1f} FPS)")

    return {
        "team": team_name,
        "url": url,
        "total_score": total_score,
        "acc_score": round(acc_score, 2),
        "speed_score": round(speed_score, 2),
        "stab_score": round(stab_score, 2),
        "f1_score": round(f1, 4),
        "avg_ms": round(avg_ms, 1),
        "fps": round(fps, 1),
        "status": "完成"
    }

async def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    teams_file = os.path.join(base_dir, "teams.csv")
    gt_file = os.path.join(base_dir, "ground_truth.json")
    output_file = os.path.join(base_dir, "leaderboard.csv")

    samples = load_test_samples(gt_file)
    print(f"📦 已載入 {len(samples)} 筆測試資料（含圖片與影片幀）")

    teams = []
    with open(teams_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("url"):
                teams.append((row["team"].strip(), row["url"].strip()))

    results = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        for team_name, url in teams:
            res = await judge_team(browser, team_name, url, samples)
            results.append(res)
        await browser.close()

    # 依總分由高到低排序
    results.sort(key=lambda x: x["total_score"], reverse=True)

    with open(output_file, "w", newline="", encoding="utf-8-sig") as f:
        fieldnames = ["rank", "team", "total_score", "acc_score", "speed_score", "stab_score", "f1_score", "avg_ms", "fps", "status", "url"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, r in enumerate(results, start=1):
            r["rank"] = idx
            writer.writerow(r)

    print(f"\n🏆 評測完成！排行榜已儲存至：{output_file}")

if __name__ == "__main__":
    asyncio.run(main())

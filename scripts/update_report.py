"""Đồng bộ các bảng E3/E5 đã hoàn tất vào báo cáo; không chọn lại cấu hình."""
import json
import pandas as pd
from _common import ROOT, RESULTS
from _conditions import CONDITIONS, LABELS
from evaluate_conditions import bootstrap


def cluster_e3():
    data = pd.read_csv(RESULTS / "E3" / "e3_per_plate.csv")
    rows, differences = [], []
    for (tier, method), g in data.groupby(["tier", "method"]):
        lo, hi = bootstrap(g.exact, g["gt"])
        rows.append(dict(tier=tier, method=method, n_images=len(g), n_plate_groups=g["gt"].nunique(),
                         exact=g.exact.mean(), ci_low=lo, ci_high=hi))
    for tier, g in data.groupby("tier"):
        p = g.pivot(index="id", columns="method", values="exact")
        keys = g.drop_duplicates("id").set_index("id")["gt"].reindex(p.index)
        for method, ref in (("proposed", "baseline_otsu"), ("closing_sauvola", "proposed"),
                            ("closing_sauvola", "ref_sauvola")):
            delta = p[method] - p[ref]
            lo, hi = bootstrap(delta, keys)
            differences.append(dict(tier=tier, method=method, reference=ref, delta=delta.mean(),
                                    ci_low=lo, ci_high=hi))
    pd.DataFrame(rows).to_csv(RESULTS / "E3" / "e3_cluster_ci95.csv", index=False)
    pd.DataFrame(differences).to_csv(RESULTS / "E3" / "e3_paired_cluster.csv", index=False)


def main():
    report_path = ROOT / "docs" / "BAO_CAO.md"
    report = report_path.read_text(encoding="utf-8")
    e5 = pd.read_csv(RESULTS / "E5" / "e5_by_tier_ci95.csv")
    metadata = json.loads((RESULTS / "E5" / "metadata.json").read_text(encoding="utf-8"))
    config = json.loads(metadata["config"]["robust.json"])
    table = e5[e5.tier == "all"].set_index(["cond", "method"])
    n_images = int(table.n_images.iloc[0])
    n_groups = int(table.n_plate_groups.iloc[0])
    per_tier = metadata["arguments"]["per_tier"]
    repeats = metadata["arguments"]["repeats"]
    dev_n = len(pd.read_csv(RESULTS / "optimization_dev_manifest.csv"))
    votes_n = pd.read_csv(RESULTS / "optimization_vote_details.csv").id.nunique()
    lines = ["### 8.4. Mở rộng: thiếu sáng và mờ (E5)", "",
             f"Đánh giá trên **{n_images} ảnh test cũ**, lấy tối đa {per_tier} ảnh/tầng, gồm {n_groups} nội dung biển khác nhau.",
             f"Mỗi ảnh được kiểm tra ở 10 điều kiện. Bốn điều kiện có nhiễu chạy {repeats} seed độc lập",
             "theo ID/lượt lặp; các điều kiện còn lại chạy một lần. Mọi phương pháp nhận cùng",
             "ảnh suy giảm. Seed không được coi là ảnh độc lập; khoảng tin cậy bootstrap 2.000",
             "lượt giữ toàn bộ ảnh của cùng nội dung biển trong một cụm.", "",
             "Bảng dưới là **tỷ lệ đọc đúng toàn biển**, không phải độ chính xác ký tự.", "",
             "| Điều kiện | Otsu | P lõi | Sauvola | Bù sáng + Sauvola | Chế độ thực tế [CI 95%] |",
             "|---|---:|---:|---:|---:|---:|"]
    for cond, label in zip(CONDITIONS, LABELS):
        vals = [table.loc[(cond, method)].exact for method in ("baseline_otsu", "proposed", "ref_sauvola", "closing_sauvola")]
        robust = table.loc[(cond, "robust")]
        lines.append("| " + label + " | " + " | ".join(f"{v:.1%}" for v in vals) +
                     f" | {robust.exact:.1%} [{robust.exact_ci_low:.1%}; {robust.exact_ci_high:.1%}] |")
    lines += ["", "![E5 — thiếu sáng và mờ](../results/E5/e5_dieu_kien_kho.png)", "",
              "![E5 — ca cải thiện và thất bại](../results/E5/e5_examples.png)", "",
              f"**Chọn cấu hình.** Sáu cấu hình bù sáng + Sauvola được khảo sát trên {dev_n} ảnh dev",
              f"với bốn điều kiện. Ba cấu hình bỏ phiếu được so sánh trên {votes_n} ảnh dev",
              "với năm điều kiện. Mục tiêu là trung bình đều exact qua tầng và điều kiện.",
              f"Cấu hình khóa là `{config['profile']}`. Điểm dev: " + "; ".join(f"{k}: {v:.1%}" for k, v in config['scores'].items()) + ".",
              "Khi hòa điểm ưu tiên cấu hình ít nhánh hơn. Bản lai được giữ làm phương",
              "pháp so sánh, không khẳng định nó tốt hơn trong mọi điều kiện.", "",
              "**Ablation E5.** `proposed_augmented` giữ nguyên P lõi và thay riêng classifier",
              "để đo ảnh hưởng tăng cường dữ liệu; `robust_legacy` và `robust` dùng cùng bộ",
              "phân loại tăng cường, giúp đối chiếu cấu hình bỏ phiếu đã chọn.", "",
              "**Dữ liệu kiểm tra.** Đây là tối/mờ giả lập trên ảnh biển thật đã cắt, không phải",
              "thử nghiệm thu nhận ảnh ban đêm hoặc mờ chuyển động thật. Test cũ đã được dùng",
              "chẩn đoán v1→v2; chưa có tập ảnh mới để xác nhận mù. Các số ở đây là đánh giá",
              "mở rộng trên test cũ, không phải chứng minh tối ưu toàn cục.", "",
              "CSV theo ảnh/seed, phân tầng, CI và chênh lệch cặp nằm trong `results/E5/`.",
              "`metadata.json` lưu cấu hình và SHA-256 mô hình. Thời gian robust trong CSV là",
              "thời gian pool ứng viên dùng chung khi chạy nhiều worker, không phải latency",
              "của cấu hình triển khai riêng.", ""]
    start = report.index("### 8.4.")
    end = report.find("\n### 8.5.", start)
    if end < 0:
        end = report.index("\n## 9.", start)
    report = report[:start] + "\n".join(lines) + report[end:]
    # Đồng bộ bảng E3, giữ nhận xét/thảo luận xung quanh.
    exact = pd.read_csv(RESULTS / "E3" / "e3_exact.csv", index_col=0)
    accuracy = pd.read_csv(RESULTS / "E3" / "e3_char_acc.csv", index_col=0)
    labels = {"baseline_otsu": "Baseline Otsu", "ablation_gauss": "Nền Gauss + chia",
              "ref_clahe": "CLAHE + Otsu", "ref_sauvola": "Sauvola", "proposed_v1": "Đề xuất v1",
              "proposed": "Đề xuất v2", "closing_sauvola": "Bù sáng + Sauvola", "proposed_no_format": "P v2 bỏ định dạng"}
    lines = ["| Phương pháp | Nhẹ (457) | Trung bình (328) | Nặng (92) | Toàn tập |", "|---|---:|---:|---:|---:|"]
    for method, row in exact.iterrows():
        cells = [f"{row.iloc[i]:.3f} ({accuracy.loc[method].iloc[i]:.3f})" for i in range(3)]
        lines.append("| " + labels[method] + " | " + " | ".join(cells) + f" | {row.iloc[3]:.3f} |")
    start = report.index("| Phương pháp | Nhẹ (457)")
    end = report.index("\nKhoảng tin cậy", start)
    report = report[:start] + "\n".join(lines) + "\n" + report[end:]
    report_path.write_text(report, encoding="utf-8")
    cluster_e3()
    print("Updated docs/BAO_CAO.md and clustered E3 intervals")


if __name__ == "__main__":
    main()

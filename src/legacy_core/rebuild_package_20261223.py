# -*- coding: utf-8 -*-
"""Rebuild DUMM material package after the T3-H/T3-H-P/T3c-P addendum."""
import hashlib, json, os, shutil, zipfile
from datetime import datetime

ROOT = r"G:\DSH RUN\v41_nsml_min"
COOP = os.path.join(ROOT, "_coop")
PKG = os.path.join(ROOT, "DUMM_submission_20261223", "材料包")
ZIPNAME = "DUMM-材料包-20261223.zip"

copies = {
    "t3h_pointer_teacher.py": "代码/t3h_pointer_teacher.py",
    "t3h_pointer_attention.py": "代码/t3h_pointer_attention.py",
    "t3h_pointer_native.py": "代码/t3h_pointer_native.py",
    "t3h_pointer_ce_only.py": "代码/t3h_pointer_ce_only.py",
    "t3c_self_pointer.py": "代码/t3c_self_pointer.py",
    "t3c_self_pointer_rep.py": "代码/t3c_self_pointer_rep.py",
    "t3c_wrongcue.py": "代码/t3c_wrongcue.py",
    "t3u_unified.py": "代码/t3u_unified.py",
    "t3u_unified_rep.py": "代码/t3u_unified_rep.py",
    "t3u_mem2_seed1.py": "代码/t3u_mem2_seed1.py",
    "t3u_qk_seed1.py": "代码/t3u_qk_seed1.py",
    "t3u_v2_qk.py": "代码/t3u_v2_qk.py",
    "t3u_v2_4slot.py": "代码/t3u_v2_4slot.py",
    "t3u_nsml_store.py": "代码/t3u_nsml_store.py",
    "t3u_nsml_read.py": "代码/t3u_nsml_read.py",
    "t3u_nsml_read_node.py": "代码/t3u_nsml_read_node.py",
    "t3u_nsml_reload.py": "代码/t3u_nsml_reload.py",
    "t3u_nsml_reload_eval.py": "代码/t3u_nsml_reload_eval.py",
    "t3u_nsml_first.py": "代码/t3u_nsml_first.py",
    "t4r_t3u_slow.py": "代码/t4r_t3u_slow.py",
    "v5_toy_car_smoke.py": "代码/v5_toy_car_smoke.py",
    "v5_toy_car_gate.py": "代码/v5_toy_car_gate.py",
    "v5_toy_car_correction.py": "代码/v5_toy_car_correction.py",
    "v5_factory_bootstrap.py": "代码/v5_factory_bootstrap.py",
    "v5_factory_bootstrap_eval.py": "代码/v5_factory_bootstrap_eval.py",
    "scale20m_smoke.py": "代码/scale20m_smoke.py",
    "scale20m_dml_probe.py": "代码/scale20m_dml_probe.py",
    "scale20m_dml_train_smoke.py": "代码/scale20m_dml_train_smoke.py",
    "scale20m_dml_train300.py": "代码/scale20m_dml_train300.py",
    "scale20m_dml_train600.py": "代码/scale20m_dml_train600.py",
    "scale_ceiling_probe.py": "代码/scale_ceiling_probe.py",
    "scale20m_keyhead_probe.py": "代码/scale20m_keyhead_probe.py",
    "scale20m_keyhead_probe2.py": "代码/scale20m_keyhead_probe2.py",
    "scale20m_memfix_probe.py": "代码/scale20m_memfix_probe.py",
    "nsml_archive_contract.py": "代码/nsml_archive_contract.py",
    "nsml_paged_stream.py": "代码/nsml_paged_stream.py",
    "nsml_local_store_contract.py": "代码/nsml_local_store_contract.py",
    "nsml_bootstrap_contract.py": "代码/nsml_bootstrap_contract.py",
    "nsml_node_id_contract.py": "代码/nsml_node_id_contract.py",
    "t3h_pointer_teacher_pre_registration.md": "证据/t3h_pointer_teacher_pre_registration.md",
    "t3h_pointer_teacher_results.md": "证据/t3h_pointer_teacher_results.md",
    "t3h_pointer_attention_results.md": "证据/t3h_pointer_attention_results.md",
    "t3c_native_pointer_results.md": "证据/t3c_native_pointer_results.md",
    "t3h_pointer_ce_only_pre_registration.md": "证据/t3h_pointer_ce_only_pre_registration.md",
    "t3h_pointer_ce_only_results.md": "证据/t3h_pointer_ce_only_results.md",
    "t3c_self_pointer_pre_registration.md": "证据/t3c_self_pointer_pre_registration.md",
    "t3c_self_pointer_results.md": "证据/t3c_self_pointer_results.md",
    "t3c_self_pointer_rep_pre_registration.md": "证据/t3c_self_pointer_rep_pre_registration.md",
    "t3c_self_pointer_rep_results.md": "证据/t3c_self_pointer_rep_results.md",
    "t3c_self_pointer_wrongcue_pre_registration.md": "证据/t3c_self_pointer_wrongcue_pre_registration.md",
    "t3c_self_pointer_wrongcue_results.md": "证据/t3c_self_pointer_wrongcue_results.md",
    "t3u_unified_pre_registration.md": "证据/t3u_unified_pre_registration.md",
    "t3u_unified_results.md": "证据/t3u_unified_results.md",
    "t3u_unified_rep_pre_registration.md": "证据/t3u_unified_rep_pre_registration.md",
    "t3u_unified_rep_results.md": "证据/t3u_unified_rep_results.md",
    "t3u_mem2_seed1_pre_registration.md": "证据/t3u_mem2_seed1_pre_registration.md",
    "t3u_mem2_seed1_results.md": "证据/t3u_mem2_seed1_results.md",
    "t3u_qk_read_seed1_pre_registration.md": "证据/t3u_qk_read_seed1_pre_registration.md",
    "t3u_qk_seed1_results.md": "证据/t3u_qk_seed1_results.md",
    "t3u_v2_qk_pre_registration.md": "证据/t3u_v2_qk_pre_registration.md",
    "t3u_v2_qk_results.md": "证据/t3u_v2_qk_results.md",
    "t3u_v2_4slot_pre_registration.md": "证据/t3u_v2_4slot_pre_registration.md",
    "t3u_v2_4slot_results.md": "证据/t3u_v2_4slot_results.md",
    "t3u_nsml_store_pre_registration.md": "证据/t3u_nsml_store_pre_registration.md",
    "t3u_nsml_store_results.md": "证据/t3u_nsml_store_results.md",
    "t3u_nsml_store_results.json": "证据/t3u_nsml_store_results.json",
    "t3u_nsml_read_pre_registration.md": "证据/t3u_nsml_read_pre_registration.md",
    "t3u_nsml_read_results.md": "证据/t3u_nsml_read_results.md",
    "t3u_nsml_read_results.json": "证据/t3u_nsml_read_results.json",
    "t3u_nsml_read_dupkey_diagnostic.md": "证据/t3u_nsml_read_dupkey_diagnostic.md",
    "t3u_nsml_read_node_pre_registration.md": "证据/t3u_nsml_read_node_pre_registration.md",
    "t3u_nsml_read_node_results.md": "证据/t3u_nsml_read_node_results.md",
    "t3u_nsml_read_node_results.json": "证据/t3u_nsml_read_node_results.json",
    "t3u_nsml_reload_pre_registration.md": "证据/t3u_nsml_reload_pre_registration.md",
    "t3u_nsml_reload_meta.json": "证据/t3u_nsml_reload_meta.json",
    "t3u_nsml_reload_results.json": "证据/t3u_nsml_reload_results.json",
    "t3u_nsml_reload_results.md": "证据/t3u_nsml_reload_results.md",
    "t3u_nsml_first_pre_registration.md": "证据/t3u_nsml_first_pre_registration.md",
    "t3u_nsml_first_results.md": "证据/t3u_nsml_first_results.md",
    "t3u_nsml_first_results.json": "证据/t3u_nsml_first_results.json",
    "t4r_t3u_slow_pre_registration.md": "证据/t4r_t3u_slow_pre_registration.md",
    "t4r_t3u_slow_results.md": "证据/t4r_t3u_slow_results.md",
    "t4r_t3u_slow_results.json": "证据/t4r_t3u_slow_results.json",
    "v5_toy_car_smoke_pre_registration.md": "证据/v5_toy_car_smoke_pre_registration.md",
    "v5_toy_car_smoke_results.md": "证据/v5_toy_car_smoke_results.md",
    "v5_toy_car_smoke_results.json": "证据/v5_toy_car_smoke_results.json",
    "v5_toy_car_gate_pre_registration.md": "证据/v5_toy_car_gate_pre_registration.md",
    "v5_toy_car_gate_results.md": "证据/v5_toy_car_gate_results.md",
    "v5_toy_car_gate_results.json": "证据/v5_toy_car_gate_results.json",
    "v5_toy_car_correction_pre_registration.md": "证据/v5_toy_car_correction_pre_registration.md",
    "v5_toy_car_correction_results.md": "证据/v5_toy_car_correction_results.md",
    "v5_toy_car_correction_results.json": "证据/v5_toy_car_correction_results.json",
    "v5_factory_bootstrap_pre_registration.md": "证据/v5_factory_bootstrap_pre_registration.md",
    "v5_factory_bootstrap_results.md": "证据/v5_factory_bootstrap_results.md",
    "v5_factory_bootstrap_results.json": "证据/v5_factory_bootstrap_results.json",
    "factory_toy_v5/factory_manifest.json": "证据/factory_toy_v5_manifest.json",
    "scale20m_smoke_pre_registration.md": "证据/scale20m_smoke_pre_registration.md",
    "scale20m_smoke_results.md": "证据/scale20m_smoke_results.md",
    "scale20m_smoke_results.json": "证据/scale20m_smoke_results.json",
    "scale20m_dml_pre_registration.md": "证据/scale20m_dml_pre_registration.md",
    "scale20m_dml_results.md": "证据/scale20m_dml_results.md",
    "scale20m_dml_results.json": "证据/scale20m_dml_results.json",
    "scale20m_dml_train_pre_registration.md": "证据/scale20m_dml_train_pre_registration.md",
    "scale20m_dml_train_results.md": "证据/scale20m_dml_train_results.md",
    "scale20m_dml_train_results.json": "证据/scale20m_dml_train_results.json",
    "scale20m_dml_train300_pre_registration.md": "证据/scale20m_dml_train300_pre_registration.md",
    "scale20m_dml_train300_results.md": "证据/scale20m_dml_train300_results.md",
    "scale20m_dml_train300_results.json": "证据/scale20m_dml_train300_results.json",
    "scale20m_dml_train600_pre_registration.md": "证据/scale20m_dml_train600_pre_registration.md",
    "scale20m_dml_train600_results.md": "证据/scale20m_dml_train600_results.md",
    "scale20m_dml_train600_results.json": "证据/scale20m_dml_train600_results.json",
    "scale_ceiling_pre_registration.md": "证据/scale_ceiling_pre_registration.md",
    "scale_ceiling_results.md": "证据/scale_ceiling_results.md",
    "scale_ceiling_results.json": "证据/scale_ceiling_results.json",
    "scale_ceiling_results_2560.json": "证据/scale_ceiling_results_2560.json",
    "scale_ceiling_results_3584.json": "证据/scale_ceiling_results_3584.json",
    "scale_ceiling_results_5800.json": "证据/scale_ceiling_results_5800.json",
    "scale20m_keyhead_pre_registration.md": "证据/scale20m_keyhead_pre_registration.md",
    "scale20m_keyhead_results.md": "证据/scale20m_keyhead_results.md",
    "scale20m_keyhead_results.json": "证据/scale20m_keyhead_results.json",
    "scale20m_keyhead.pt": "证据/scale20m_keyhead.pt",
    "scale20m_keyhead2_pre_registration.md": "证据/scale20m_keyhead2_pre_registration.md",
    "scale20m_keyhead2_results.md": "证据/scale20m_keyhead2_results.md",
    "scale20m_keyhead2_results.json": "证据/scale20m_keyhead2_results.json",
    "scale20m_keyhead2.pt": "证据/scale20m_keyhead2.pt",
    "scale20m_memfix_pre_registration.md": "证据/scale20m_memfix_pre_registration.md",
    "scale20m_memfix_results.md": "证据/scale20m_memfix_results.md",
    "scale20m_memfix_results.json": "证据/scale20m_memfix_results.json",
    "nsml_archive_contract_pre_registration.md": "证据/nsml_archive_contract_pre_registration.md",
    "nsml_archive_contract_results.md": "证据/nsml_archive_contract_results.md",
    "nsml_paged_stream_pre_registration.md": "证据/nsml_paged_stream_pre_registration.md",
    "nsml_paged_stream_results.md": "证据/nsml_paged_stream_results.md",
    "nsml_local_store_pre_registration.md": "证据/nsml_local_store_pre_registration.md",
    "nsml_local_store_results.md": "证据/nsml_local_store_results.md",
    "nsml_local_store_file.json": "证据/nsml_local_store_file.json",
    "nsml_bootstrap_pre_registration.md": "证据/nsml_bootstrap_pre_registration.md",
    "nsml_bootstrap_results.md": "证据/nsml_bootstrap_results.md",
    "nsml_bootstrap_results.json": "证据/nsml_bootstrap_results.json",
    "nsml_first_utterance_store.json": "证据/nsml_first_utterance_store.json",
    "nsml_node_id_pre_registration.md": "证据/nsml_node_id_pre_registration.md",
    "nsml_node_id_results.md": "证据/nsml_node_id_results.md",
    "nsml_node_id_results.json": "证据/nsml_node_id_results.json",
    "NSML-本体-模态-权重三层-20261223.md": "证据/NSML-本体-模态-权重三层-20261223.md",
    "T3c-后补-20261223.md": "证据/T3c-后补-20261223.md",
    "T4-T3-T5-结论-20261223.md": "证据/T4-T3-T5-结论-20261223.md",
    "整车进度-20261222.md": "证据/整车进度-20261222.md",
    os.path.join(ROOT, "DUMM_submission_20261223", "论文", "DUMM-论文-v2-审后.md"): "论文/DUMM-论文-v2-审后.md",
}

for src, dst in copies.items():
    srcp = src if os.path.isabs(src) else os.path.join(COOP, src)
    dstp = os.path.join(PKG, dst.replace("/", os.sep))
    os.makedirs(os.path.dirname(dstp), exist_ok=True)
    shutil.copyfile(srcp, dstp)
    print("COPY", srcp, "->", dstp)

oldp = os.path.join(PKG, "manifest.json")
old = json.load(open(oldp, encoding="utf-8")) if os.path.exists(oldp) else {"files": []}
oldmap = {e["path"]: e for e in old.get("files", [])}

files = []
for root, dirs, fs in os.walk(PKG):
    dirs.sort(); fs.sort()
    for fn in fs:
        if fn == "manifest.json" or fn == ZIPNAME:
            continue
        p = os.path.join(root, fn)
        rel = os.path.relpath(p, PKG).replace(os.sep, "/")
        data = open(p, "rb").read()
        src = oldmap.get(rel, {}).get("source") or ("_coop/" + fn if fn in copies or any(os.path.basename(s) == fn for s in copies) else "generated")
        files.append({"path": rel, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "source": src})

manifest = dict(old)
manifest["generated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
manifest["file_count"] = len(files)
manifest["total_bytes"] = sum(e["bytes"] for e in files)
manifest["files"] = files
with open(oldp, "w", encoding="utf-8", newline="\n") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=1)
print("MANIFEST", manifest["file_count"], manifest["total_bytes"])

zip_path = os.path.join(PKG, ZIPNAME)
if os.path.exists(zip_path):
    os.remove(zip_path)
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for root, dirs, fs in os.walk(PKG):
        dirs.sort(); fs.sort()
        for fn in fs:
            p = os.path.join(root, fn)
            if p == zip_path:
                continue
            rel = os.path.relpath(p, PKG).replace(os.sep, "/")
            z.write(p, rel)
print("ZIP", zip_path, os.path.getsize(zip_path))

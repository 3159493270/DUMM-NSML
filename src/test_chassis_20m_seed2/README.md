# 20M 试验底盘 · seed 20263402（非出厂）

> **试验底盘，不是整车，不是出厂包。** 当前有 **本体 + 小家伙NSML原型页表 + 手/刹车原型**；面板/真互动没接。

## 里面有什么
- `body_seed20263402.pt`：20M T3UQVec 本体权重（不含 `nsml_pages`/`nsml_count`），约 107.3MB。
- `nsml_library_seed20263402.npz`：小家伙NSML原型页表，`pages` 8000×8（4 key+4 value）、`count` 650。
- `hand_brake.py`：手 = NSML 页追加；刹车 = `min(max softmax(mem), max softmax(class)) >= threshold` 的置信门；**不是真值验证器**。
- `smoke_test.py` / `hand_brake_test.py`：读取/手刹冒烟脚本。

## 当前指标
- local 64：mem/class/key/value 全 **1.0**；archive 600..649 **.99**（原型页表）。
- 手/刹车冒烟：手写 page 650 成功（count 650→651）；gate_full **.7589**（阈值 .9 不过）、gate_no_memory .3737、gate_corrupt .7589；**gate 分不出 corrupt**。

## 已拼的整车入口（2026-12-24）
- `whole_car.py`：把现有本体 + 小家伙NSML原型页表 + `interact_bridge`（写/读/手写回）+ 测试面板 + 自检拼成一个可跑入口。
- 已验证：`whole_car.py --selftest` 全过（写 81=2/3，NSML count 650→652）；测试面板 `/api/state` 可读，UTF-8 客户端 POST `/api/chat` 读 81 返回 2。
- 边界：这是 **20M 试验底盘**的整车入口，**不是 v5 统一场车**；面板是**测试面板**，不是官方“小家伙作战大屏”；交互只有 `写 k v / 读 k` 命令级，不是自然语言聊天；没有训练好的 page/slot selector，没有同协议 3-seed full，不是出厂包。

## 缺什么（不能叫出厂/不能叫 v5 整车）
- 官方面板没接；真自然语言互动没做；页面自动寻址/自动读回生成没做；同协议 3-seed full 未完成；干净出厂包未完成；**统一 token 场/NSML 模态还没接进这辆 20M 车**。
- 不发布。

# ultralytics_yolo_test

## 兩台影片 → tracklets → shared gallery global ID → 重播影片

### 1. 製作 tracklets

不加 `--id-type` 時預設是 `pid`，shared gallery 只吃 pid。

```bash
cd /home/ubuntu/Documents/Github/ultralytics_yolo_test/integrate
../pvenv/bin/python record.py \
    ../videos/51_203_20261111_153342_153431.mp4 \
    ../videos/51_205_20261111_153342_153431.mp4 \
    --overwrite
```

### 2. 啟動 shared gallery service（保持開著）

```bash
cd /home/ubuntu/Documents/Github/ultralytics_yolo_test/shared_gallery
docker compose up -d
../pvenv/bin/python service.py --verbose
```

### 3. 重播 jsonl 取得 global ID，存成影片（另開 terminal）

```bash
cd /home/ubuntu/Documents/Github/ultralytics_yolo_test/shared_gallery
../pvenv/bin/python simulate.py \
    --updates ../results/track_updates/20261111_153342_153431/tracklets.jsonl \
    --save ../results/shared_gallery_sim/replay_jsonl.mp4 \
    --no-show --speed 0
```

<br>
<br>

## 整個資料夾批次製作 tracklets（`record_folder.sh`）

資料夾裡的 `51_203_<時間>.mp4` 和 `51_205_<時間>.mp4` 自動配對，輸出到 `<資料夾>/<id-type>/<時間>/`。

```bash
cd /home/ubuntu/Documents/Github/ultralytics_yolo_test/integrate
./record_folder.sh <資料夾> [pid|tid|both，預設 both] [其他 record.py 參數]

# 例
./record_folder.sh /run/media/ubuntu/TRANS32_2/At_Least_1_Minute/Easy both
./record_folder.sh /run/media/ubuntu/TRANS32_2/At_Least_1_Minute/Hard both --overwrite
```

已有 `tracklets.jsonl` 的組會跳過，加 `--overwrite` 重跑。

<br>
<br>

## 兩台影片直接跑 pipeline → reid-heatmap service（`simulate.sh`）

不用先做 tracklets：`simulate.sh` 直接用 pipeline 跑 `cut/output` 裡的一組影片，把 batch 送到 reid-heatmap service 取 global ID，存成影片和送出的 batch。

### 1. 外部 docker：reid-heatmap service（保持開著）

global ID 由同事的 reid-heatmap repo 提供（<https://github.com/entienlin/reid-heatmap>），放在這個 repo 外面：
`/home/ubuntu/Documents/Github/ext/reid-heatmap`。只用到它 `docker-compose.yml` 裡的 `service`，CPU 就能跑，不需要 db。

第一次（clone + build image）：

```bash
mkdir -p ~/Documents/Github/ext && cd ~/Documents/Github/ext
git clone https://github.com/entienlin/reid-heatmap.git
cd reid-heatmap
docker compose up -d --build service
```

之後：

```bash
cd ~/Documents/Github/ext/reid-heatmap
docker compose up -d service          # 啟動（restart: unless-stopped，開機後會自己起來）
docker compose ps                     # 看狀態，應該有 reid-heatmap-service-1
docker compose logs -f service        # 看 log
curl -sf http://127.0.0.1:8765/health # 確認可以連
docker compose stop service           # 停止
```

- service 在 `http://127.0.0.1:8765`，提供 `POST /track_updates`、`GET /mapping`、`POST /reset`、`GET /health`。沒開的話 `simulate.sh` 會直接報錯。
- 更新同事的程式：`git pull` 後 `docker compose restart service`。程式碼是掛進容器的，不用重 build；改到 `docker/Dockerfile` 或套件才要加 `--build`。
- 8765 和本 repo 自己的 `shared_gallery/service.py` 同一個 port，兩個只能開一個。要同時開，啟動時設 `REID_SERVICE_PORT=8766 docker compose up -d service`，再直接跑 `simulate.py --service http://127.0.0.1:8766`（`simulate.sh` 固定用 8765）。

### 2. 執行

```bash
cd /home/ubuntu/Documents/Github/ultralytics_yolo_test/shared_gallery
./simulate.sh --video <時間> [其他 simulate.py 參數]

# 例
./simulate.sh --video 20261126_104149_104223
./simulate.sh --video 20261127_153530_155030 --no-show
```

`--video` 填檔名的時間部分（`51_203_` / `51_205_` 前綴和 `.mp4` 可加可不加），會讀這一組：

- 上：`cut/output/51_203_<時間>.mp4`
- 下：`cut/output/51_205_<時間>.mp4`

輸出：

- `results/shared_gallery_sim/reid_heatmap_<時間>.mp4`：結果影片
- `results/shared_gallery_sim/reid_heatmap_<時間>.jsonl`：送出的 batch

| 參數 | 意思 |
|---|---|
| `--dir DIR` | 從 `DIR` 讀影片，不用 `cut/output` |
| `--no-show` | 不開視窗（沒有螢幕時用） |
| `--speed 1` | 用實際速度跑；預設 `0` 是越快越好 |
| `--keep` | 不先清空 shared gallery，接著上一次的 ID |

固定帶的設定：`--source pipeline --id-type both`。

<br>
<br>

## 即時 pipeline（`integrate/main.py`）

YOLO → tracker（`config.yaml` 的 `tracker.tracker_type`，目前 `bytetrack`）→ Re-ID → gallery，兩台攝影機畫在同一個視窗，排版和 `simulate.sh` 一樣（1920x1080：左邊 camera 51_203 在上、51_205 在下）。

```bash
cd /home/ubuntu/Documents/Github/ultralytics_yolo_test/integrate
```

### 1. 跑 live stream 或 video clip

**不加 `--source` 就是 live stream**：讀 `config.yaml` 的 `cameras[].url`（`rtmp://192.168.51.135:1935/rtmp_203`、`rtmp_205`）。

```bash
# live stream（不加 --source）
../pvenv/bin/python main.py --gallery per_camera

# video clip：--source 依序換掉 cam1、cam2 的 url（第一個 = 51_203、第二個 = 51_205）
../pvenv/bin/python main.py \
    --source ../cut/output/51_203_20261126_104149_104223.mp4 ../cut/output/51_205_20261126_104149_104223.mp4 \
    --gallery per_camera
```

- 影片檔名是 `51_203_<日期>_<開始>_<結束>.mp4` 時，camera_id 和畫面上的時間從檔名來。
- 影片跑完自動結束；視窗按 `q` 結束。
- 測試影片時通常加 `--no-cupola`，不把框推到 Cupola。

### 2. gallery 模式（`--gallery`）

不加時看 `config.yaml` 的 `gallery.mode`（目前 `per_camera`）。

| | `--gallery per_camera` | `--gallery shared` |
|---|---|---|
| 框上方的 ID | `ID n`：每台自己的 person_id（tracker + 本專案 Re-ID gallery），還沒認出時 `T<track_id> ?` | `G001`…：reid-heatmap service 給的 global_id，還沒拿到時 `?` |
| 畫面 | 只有兩台攝影機（960x1080） | 兩台攝影機 + 右邊 global_id 對照表 + assignment log（1920x1080） |
| 需要 | 無 | reid-heatmap service（見上一節，`docker compose up -d service`） |

```bash
# shared：global ID 由 reid-heatmap service 給（config.yaml gallery.service_url = http://192.168.51.135:8765，就是本機）
../pvenv/bin/python main.py --gallery shared --no-cupola \
    --source ../cut/output/51_203_20261126_104149_104223.mp4 ../cut/output/51_205_20261126_104149_104223.mp4

# 換別的 service，或不用 service（in-process shared gallery）
../pvenv/bin/python main.py --gallery shared --gallery-service http://127.0.0.1:8766
../pvenv/bin/python main.py --gallery shared --gallery-service none
```

注意：`gallery.service_reset: true`，每次啟動都會 `POST /reset` 清掉 service 裡的 ID；Genio 板子若同時連同一個 service 也會被清掉。

### 3. 框的畫法（`--box-type`）

不加時看 `config.yaml` 的 `display.box_type`（目前 `combined`）。兩種都是 ID 在框上方、YOLO confidence 在框下方。

| | `--box-type combined` | `--box-type separated` |
|---|---|---|
| track 框 | 顏色跟著 ID 變 | 統一紅色，ID 標籤紅底白字 |
| detection 框 | 和 track 框同一個（confidence 標籤同色） | 統一綠色細框，confidence 標籤綠底 |
| 沒被 track 到的 detection | 不畫 | 畫綠框 + confidence |

```bash
../pvenv/bin/python main.py --gallery per_camera --box-type separated \
    --source ../cut/output/51_203_20261126_104149_104223.mp4 ../cut/output/51_205_20261126_104149_104223.mp4
```

### 4. 其他常用參數

| 參數 | 意思 |
|---|---|
| `--no-show` | 不開視窗（沒有 DISPLAY 時會自動關） |
| `--save DIR` | 存畫面：`DIR/per_camera_gallery.mp4` 或 `DIR/shared_gallery.mp4`（不加時看 `display.save_path`，目前 `../results/videos`） |
| `--no-cupola` | 不推框到 Cupola |
| `--layout landscape\|portrait\|cameras` | 1920x1080（預設）/ 1200x1920（Genio 720 直立螢幕）/ 舊的一台一個視窗 |

每台標題列右邊顯示 `fps`（1 / 平均 latency）和 `throughput`（實際每秒處理完幾張，上限是 input fps；處理不完的 frame 會被丟掉）。

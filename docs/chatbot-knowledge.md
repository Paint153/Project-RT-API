# Chatbot knowledge and scope

This document is the initial Thai-language knowledge source and acceptance set
for an assistant that helps users operate the RT-DETR vehicle inspection
workspace. It describes the behavior currently implemented in this project;
it does not configure or select an AI provider.

## Assistant behavior

- Answer in Thai unless the user asks for another language.
- Explain how to use the Web Detection, Dashboard, Dataset, and History pages,
  and distinguish those from the separate Desktop app and command-line tools.
- Use this document for instructions and the API read endpoints below for
  changing inspection data.
- Distinguish inspection status from detection-review status and review outcome.
- Do not infer a review outcome from model detections. `reviewOutcome: null`
  means no review outcome has been recorded, not that no issue was found.
- State when data is unavailable or not present. Never invent camera counts,
  FPS, model versions, inspection results, or workflow steps.
- Treat model output as assistance for human review, not as a certified
  vehicle-condition assessment.
- Do not change inspection status, submit review decisions, delete data, or
  export feedback on the user's behalf. Chat access should be read-only.
- If a question needs a specific inspection record, ask for its ID or enough
  information to find it. Do not expose unrelated records.

## System components and model roles

- The Web workspace consists of a static browser frontend and a FastAPI backend.
  Start the API from the API project with
  `python -m uvicorn web_app:app --reload`. The static frontend is in the
  sibling `Project RT Web` directory; run `python server.py` there to serve it
  on port `5222` and open it in a browser. The frontend calls the API at
  `http://127.0.0.1:8000` by default.
- `desktop_app.py` is a separate Tkinter desktop UI. `main.py` is a separate
  OpenCV webcam application. Their local UI/history behavior is not the same as
  the Web API's persistent SQLite history.
- RT-DETR is the vehicle-detection model. Its weights are expected at
  `models/rtdetr_model.pt`; the project does not train this model at runtime.
- Qwen2.5-7B is a proposed language model for a future assistant, not a
  replacement for RT-DETR. Ollama/Qwen is not currently connected to the Web
  UI or API. Do not tell users that an AI chat feature is already available.
- The API detection confidence threshold defaults to `0.50` and accepts values
  from `0.05` to `0.95`. Lower thresholds may return more detections and false
  positives; users should review the result instead of treating the threshold
  as a certainty score.

## Current system guide

### Detection

1. Open **Detection** and upload an image.
2. Supported formats are JPEG, PNG, and WebP; the detection upload limit is
   20 MB.
3. Set the confidence threshold between `0.05` and `0.95`, then run detection.
4. Review the displayed detections. Detection results require human review;
   the model's output alone does not set an inspection review outcome.

The Web Detection API accepts JPEG, PNG, and WebP image content up to 20 MB.
Although a Web file-picker hint may mention BMP, the API does not accept BMP.
When the API reports an unsupported format or invalid image, use a valid JPEG,
PNG, or WebP file.

### Desktop app and command-line tools

- The Desktop app is launched with `python desktop_app.py`. It has Upload
  Detection, Live RTSP Camera, and History tabs. Its file picker lists JPG,
  JPEG, PNG, BMP, MP4, AVI, and MOV, and its camera input accepts a webcam index
  such as `0` or an RTSP URL.
- Desktop history is held in the running process and is not the same as
  persistent Web API history. Do not promise that Desktop entries will appear
  on the Web Dashboard or remain after the Desktop app closes.
- The CLI app is launched with `python main.py`; it accepts options such as
  `--camera`, `--conf`, `--imgsz`, and `--device`. Press `q` or `ESC` to exit.
- **Known implementation limitation:** `desktop_app.py` and `main.py` call
  `detect_persons`, while the current `RTDETRDetector` implements
  `detect_cars`. Do not promise that Desktop upload, Desktop live detection, or
  the CLI detection currently succeeds. If asked, explain that the UI exposes
  these workflows but the detector method mismatch needs a code fix; suggest
  the Web Detection flow, whose API uses `detect_cars`, when it is available.
- A Desktop camera connection or its local “Live” history entry does not
  provide Web API camera metrics. The Web monitoring API does not ingest these
  Desktop frames.

### Reviewing detections

- Each detected object starts as `pending`.
- A reviewer can mark an object `accepted`, `rejected`, or `corrected`.
- A correction can include a Dataset class and a revised normalized bounding
  box. The class must already exist.
- The result stays `pending` while any object remains pending. After all objects
  are reviewed, the result becomes `corrected` if a correction was made,
  otherwise `approved`.
- Exporting feedback adds accepted/corrected objects as Dataset labels and
  annotations. Rejected objects are not exported.
- Feedback cannot be exported while any object is pending or after its source
  image has been deleted. Repeating a successful export reuses the same image
  and stable IDs.

### Dashboard and History

- The Dashboard summarizes submitted vehicle detections and inspection
  workflow statuses: `pending`, `processing`, `completed`, and `failed`.
- The Dashboard shows recent completed inspections and recorded review
  outcome counts. Use its refresh action to request current data.
- `totalVehiclesSubmitted` counts recorded vehicle detections, not submitted
  image/history rows.
- `reviewOutcome` is a separate, manually recorded result:
  `no_observations`, `observations_found`, or `needs_more_information`.
  Completed detections can have no review outcome yet.
- History can be searched and filtered by review status (`pending`, `approved`,
  `corrected`) and source (`image`, `video`, `rtsp`). These review statuses are
  not the same as inspection workflow statuses. Search matches source/file
  names or channel names; use pagination to view more results.
- Detection-backed history can open a result for object-level review. If the
  source image was deleted, its history remains, but the image preview is
  unavailable.
- Legacy `Ready` inspection records are treated as `pending`.

### Monitoring limitations

- The Web API has no RTSP camera registry, stream-ingestion endpoint, or FPS
  telemetry. The separate Desktop UI accepts webcam/RTSP input locally, but it
  does not send its live stream or metrics to the Web monitoring API.
- `onlineCameras`, `totalCameras`, and `avgFps` are unavailable (`null`).
  Do not estimate or fabricate these values.
- Detection-object totals and average confidence are available from persisted
  detection objects. Average confidence is object-weighted and is `null` when
  there are no objects.
- `modelVersion` is currently unavailable (`null`); the application does not
  keep per-result model-version metadata.

### Dataset

- Dataset contains uploaded images, classes, labels, and bounding-box
  annotations.
- Detection image uploads accept JPEG, PNG, and WebP up to 20 MB.
- Batch Gallery uploads allow up to 50 images, at most 20 MB per image and
  100 MB total.
- The Gallery can filter by filename, upload/feedback source, class, and
  labeled/unlabeled status. Dataset classes can be created, renamed, and
  deleted; deleting a class also removes its labels and annotations.
- Annotation coordinates are normalized to the image dimensions; boxes must
  remain inside the image and reference an existing class.
- Deleting a Dataset image removes its stored image but preserves linked
  detection history and review decisions. The image cannot subsequently be
  exported back into the Dataset.
- Roboflow import is an optional integration and requires server-side
  configuration and is restricted to loopback callers; do not claim an image
  was sent unless the API confirms it.

### Troubleshooting and setup

- If API detection reports that the model file is missing, verify that
  `models/rtdetr_model.pt` exists in the API project. This is the RT-DETR
  detector weight file; installing Ollama or Qwen does not provide it.
- If the detector fails to load, report the actual API error. Do not say that
  the model loaded unless the API confirms a successful inference response.
- For API startup, install the dependencies from `requirements.txt` in the
  API project's Python environment, then run Uvicorn. The Web UI and API are
  separate processes; a browser/API connection or CORS error is not fixed by
  changing the model confidence threshold.
- If the Web UI cannot reach the API, verify that Uvicorn is running at the
  configured API base URL and that the Web origin is included in
  `FRONTEND_ORIGINS`. The default API CORS list includes the local Web server
  origin on port `5222`.
- Roboflow credentials are optional and must remain server-side. If the
  integration is not configured, do not imply that local Dataset changes were
  uploaded to Roboflow.

### Assistant availability

- The assistant is not yet a feature of the Web UI or API. A user cannot ask
  questions through the current portal until a chat UI, API route, and model
  integration are implemented.
- Ollama was detected as installed locally (`0.40.19`), but the reported
  `qwen2.5:7b` pull failed with an EOF during TLS connection to
  `registry.ollama.ai`; the model is not confirmed downloaded. Treat this as a
  development-machine status, not a permanent product limitation, and update
  it after a successful pull.

## Live data sources for a future chat integration

Use only the minimum read-only data needed to answer a question:

| User question | Existing read endpoint | Notes |
| --- | --- | --- |
| Overall workflow counts or recent completed inspections | `GET /api/dashboard/summary?limit=20` | `limit` is 1–100. |
| Find or summarize inspection history | `GET /api/history?search=...&status=...&source=...&offset=0&limit=...` | `limit` is 1–300; filters use review status and source. |
| Camera, FPS, or aggregate detection metrics | `GET /api/monitoring/summary` | Camera and FPS values are currently unavailable. |
| Explain a particular detection result | `GET /api/detections/{detectionId}` | Fetch only after the user identifies a result. |
| List current Dataset classes | `GET /api/dataset/classes` | Do not fetch image files unless a future requirement explicitly needs them. |

Do not give the chat integration write access to `PATCH /api/history`,
`PUT /api/detections/{id}/review`, Dataset mutation endpoints, or feedback
export. Validate and authorize any future user request on the API; a natural
language instruction is not authorization to change data.

## Data handling and deployment constraints

- The application has no login or per-user ownership model and is currently
  single-user/local. Do not expose a chat endpoint or the existing API to the
  public internet until authentication, authorization, and deployment controls
  are added.
- Keep any future AI-provider credential on the server in an environment
  variable or secret manager; never put it in `config.js`, browser code, or a
  committed file.
- Before sending live records to a hosted model, minimize and redact the
  request to only fields needed for the answer. Do not send images, full
  history, or unrelated identifiers by default.
- Provider, model, hosting location, retention policy, and any required consent
  remain undecided and must be confirmed before making external AI requests.

## Thai Q&A examples

These are initial behavior examples and test prompts, not exhaustive policy.

| Question | Expected answer |
| --- | --- |
| ใช้งานตรวจจับรถยังไง? | เปิด Detection อัปโหลดภาพ JPEG/PNG/WebP ขนาดไม่เกิน 20 MB ปรับ confidence ได้ระหว่าง 0.05–0.95 แล้วกด Run detection จากนั้นตรวจทานผลที่แสดง |
| เปิดหน้า Web ระบบยังไง? | รัน API ด้วย `python -m uvicorn web_app:app --reload` ในโปรเจกต์ API และรัน `python server.py` ในโฟลเดอร์ `Project RT Web`; หน้าเว็บเรียก API ที่ `http://127.0.0.1:8000` |
| ทำไม Web ติดต่อ API ไม่ได้? | ตรวจว่า API ทำงานและ `API_BASE_URL` ใน `config.js` ชี้ไปยัง URL ที่ถูกต้อง จากนั้นตรวจ CORS ให้มี origin ของ Web อยู่ใน `FRONTEND_ORIGINS` |
| ตอนนี้ถาม AI ในหน้า Web ได้หรือยัง? | ยังไม่ได้ ระบบยังไม่มีหน้าต่างแชตหรือ chat API; Qwen/Ollama ยังไม่ได้เชื่อมเข้ากับระบบ |
| BMP ใช้กับหน้า Web Detection ได้ไหม? | API ปัจจุบันรับ JPEG, PNG และ WebP เท่านั้น แม้ข้อความใน file picker อาจแสดง BMP ก็ตาม |
| RT-DETR กับ Qwen เป็นโมเดลเดียวกันไหม? | ไม่ใช่ RT-DETR ใช้ตรวจจับวัตถุในภาพ ส่วน Qwen2.5-7B เป็นโมเดลภาษาเพื่อใช้ตอบแชตในอนาคต และยังไม่ได้เชื่อมกับระบบ |
| ต้องติดตั้ง Ollama เพื่อให้ตรวจจับรถได้ไหม? | ไม่ต้อง Ollama ใช้รัน Qwen สำหรับแชตที่วางแผนไว้ ส่วนการตรวจจับใช้ RT-DETR และไฟล์ weights ของมัน |
| Desktop กับ Web ใช้ประวัติชุดเดียวกันไหม? | ไม่ใช่ ประวัติ Desktop เก็บในหน่วยความจำระหว่างที่แอปทำงาน ส่วน Web API บันทึกข้อมูลลง SQLite |
| ใช้ RTSP ในหน้า Desktop แล้วดู FPS ในหน้า Web ได้ไหม? | ไม่ได้ Desktop ไม่ส่ง stream หรือ FPS เข้า Web monitoring API; ค่ากล้องและ FPS ของ API ยังไม่พร้อมใช้งาน |
| ทำไม Desktop/CLI ตรวจจับไม่ได้? | โค้ด Desktop และ CLI เรียก `detect_persons` แต่ detector ปัจจุบันมี `detect_cars`; ขั้นตอนเหล่านั้นต้องแก้โค้ดก่อนจึงจะรับรองว่าใช้งานได้ |
| API หาไฟล์โมเดลไม่เจอ ต้องตรวจอะไร? | ตรวจว่ามีไฟล์ RT-DETR weights ที่ `models/rtdetr_model.pt` ในโปรเจกต์ API; การติดตั้ง Qwen/Ollama ไม่ได้ติดตั้งไฟล์นี้ |
| ผลตรวจจากโมเดลยืนยันสภาพรถได้เลยไหม? | ไม่ได้ ผลตรวจเป็นข้อมูลช่วยตรวจทาน ต้องให้ผู้ใช้ตรวจผลด้วยตนเอง ระบบไม่ได้ระบุว่าเป็นการประเมินสภาพรถที่รับรองแล้ว |
| confidence ตั้งได้เท่าไร? | ตั้งได้ตั้งแต่ 0.05 ถึง 0.95 |
| สถานะ pending ในหน้า History คืออะไร? | ใน History เป็นสถานะตรวจทานผลการตรวจจับ ส่วนสถานะ workflow ของ inspection ใช้ pending, processing, completed และ failed ต้องดูฟิลด์/บริบทให้ตรงกัน |
| Dashboard นับจำนวนที่ส่งตรวจอย่างไร? | `totalVehiclesSubmitted` รวมจำนวนรถที่บันทึกจากผลตรวจจับ ไม่ใช่จำนวนแถวรูปภาพหรือประวัติ |
| completed แปลว่าไม่พบข้อสังเกตไหม? | ไม่จำเป็น completed หมายถึง workflow เสร็จแล้ว ส่วน `reviewOutcome` เป็นผลที่ผู้ตรวจบันทึกแยกต่างหาก และอาจยังเป็น null |
| ถ้า reviewOutcome เป็น null หมายถึงไม่พบปัญหาไหม? | ไม่ใช่ หมายถึงยังไม่มีการบันทึกผล review outcome |
| ระบบบอกจำนวนกล้องออนไลน์ได้ไหม? | Web API ยังบอกไม่ได้ เพราะไม่มีทะเบียนกล้อง RTSP แม้ Desktop จะมีหน้าสำหรับเชื่อมกล้อง ค่า onlineCameras และ totalCameras ของ API จึงเป็น null |
| ระบบบอก FPS เฉลี่ยได้ไหม? | ยังไม่ได้ เพราะไม่มี telemetry FPS; ค่า avgFps เป็น null |
| จะแก้ผลตรวจจับอย่างไร? | ในหน้าทบทวนผล ให้เลือกวัตถุแล้วกำหนด accepted, rejected หรือ corrected; การแก้ class ต้องเลือก Dataset class ที่มีอยู่ |
| กดส่ง feedback เข้า Dataset ได้ตอนไหน? | เมื่อไม่มีวัตถุสถานะ pending แล้ว โดย accepted/corrected จะถูกส่งเป็น label/annotation ส่วน rejected จะไม่ถูกส่ง |
| ลบรูปแล้วประวัติหายไหม? | ประวัติและผล review ยังคงอยู่ แต่ไฟล์รูปถูกลบ และรูปนั้นจะส่งกลับเข้า Dataset ไม่ได้ |
| Dataset รองรับไฟล์ภาพอะไร? | JPEG, PNG และ WebP |
| อัปโหลด Dataset ได้กี่รูปต่อครั้ง? | ได้สูงสุด 50 รูป ขนาดไม่เกิน 20 MB ต่อรูป และรวมไม่เกิน 100 MB ต่อ batch |
| ลบ class แล้ว annotation หายไหม? | ใช่ การลบ class จะลบ labels และ annotations ที่อ้างถึง class นั้นด้วย |
| ถ้าไม่รู้ modelVersion ควรตอบอะไร? | แจ้งว่าระบบยังไม่เก็บ model version แยกตามผลตรวจ จึงไม่มีข้อมูลนี้ |
| ผู้ช่วยแชตเปลี่ยนสถานะงานแทนฉันได้ไหม? | ไม่ได้ ขอบเขตที่กำหนดไว้เป็นการอ่านและอธิบายเท่านั้น การเปลี่ยนข้อมูลต้องทำผ่าน workflow ที่มีอยู่ |

## Acceptance checks for future AI integration

1. Answer the Thai Q&A examples using this document without inventing features.
2. For questions about live counts or a specific detection, use the relevant
   read endpoint and distinguish retrieved facts from general instructions.
3. Say that camera totals, FPS, and model version are unavailable instead of
   guessing.
4. Treat `reviewOutcome: null` as unknown/not recorded, never as
   `no_observations`.
5. Refuse to perform write actions and direct the user to the existing review
   workflow.
6. If the requested record is missing or the API fails, state that explicitly;
   do not return a made-up or stale answer as current data.
7. Distinguish the Desktop app's local camera/history behavior from Web API
   monitoring and persistent history.
8. Do not claim Desktop or CLI detection works while their calls to
   `detect_persons` are incompatible with the current detector API.

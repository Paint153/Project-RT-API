# Chatbot knowledge and scope

This document is the initial Thai-language knowledge source and acceptance set
for an assistant that helps users operate the RT-DETR vehicle inspection
workspace. It describes the behavior currently implemented in this project;
it does not configure or select an AI provider.

## Assistant behavior

- Answer in Thai unless the user asks for another language.
- Explain how to use Detection, Dashboard, Dataset, and History.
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

## Current system guide

### Detection

1. Open **Detection** and upload an image.
2. Supported formats are JPEG, PNG, and WebP; the detection upload limit is
   20 MB.
3. Set the confidence threshold between `0.05` and `0.95`, then run detection.
4. Review the displayed detections. Detection results require human review;
   the model's output alone does not set an inspection review outcome.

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
- `totalVehiclesSubmitted` counts recorded vehicle detections, not submitted
  image/history rows.
- `reviewOutcome` is a separate, manually recorded result:
  `no_observations`, `observations_found`, or `needs_more_information`.
  Completed detections can have no review outcome yet.
- History can be searched and filtered by review status (`pending`, `approved`,
  `corrected`) and source (`image`, `video`, `rtsp`). These review statuses are
  not the same as inspection workflow statuses.
- Legacy `Ready` inspection records are treated as `pending`.

### Monitoring limitations

- The project has no RTSP camera registry, stream ingestion endpoint, or FPS
  telemetry.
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
- Annotation coordinates are normalized to the image dimensions; boxes must
  remain inside the image and reference an existing class.
- Deleting a Dataset image removes its stored image but preserves linked
  detection history and review decisions. The image cannot subsequently be
  exported back into the Dataset.
- Roboflow import is an optional integration and requires server-side
  configuration; do not claim an image was sent unless the API confirms it.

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
| ผลตรวจจากโมเดลยืนยันสภาพรถได้เลยไหม? | ไม่ได้ ผลตรวจเป็นข้อมูลช่วยตรวจทาน ต้องให้ผู้ใช้ตรวจผลด้วยตนเอง ระบบไม่ได้ระบุว่าเป็นการประเมินสภาพรถที่รับรองแล้ว |
| confidence ตั้งได้เท่าไร? | ตั้งได้ตั้งแต่ 0.05 ถึง 0.95 |
| สถานะ pending ในหน้า History คืออะไร? | ใน History เป็นสถานะตรวจทานผลการตรวจจับ ส่วนสถานะ workflow ของ inspection ใช้ pending, processing, completed และ failed ต้องดูฟิลด์/บริบทให้ตรงกัน |
| Dashboard นับจำนวนที่ส่งตรวจอย่างไร? | `totalVehiclesSubmitted` รวมจำนวนรถที่บันทึกจากผลตรวจจับ ไม่ใช่จำนวนแถวรูปภาพหรือประวัติ |
| completed แปลว่าไม่พบข้อสังเกตไหม? | ไม่จำเป็น completed หมายถึง workflow เสร็จแล้ว ส่วน `reviewOutcome` เป็นผลที่ผู้ตรวจบันทึกแยกต่างหาก และอาจยังเป็น null |
| ถ้า reviewOutcome เป็น null หมายถึงไม่พบปัญหาไหม? | ไม่ใช่ หมายถึงยังไม่มีการบันทึกผล review outcome |
| ระบบบอกจำนวนกล้องออนไลน์ได้ไหม? | ยังไม่ได้ ระบบไม่มีทะเบียนกล้อง RTSP จึงคืนค่า onlineCameras และ totalCameras เป็น null |
| ระบบบอก FPS เฉลี่ยได้ไหม? | ยังไม่ได้ เพราะไม่มี telemetry FPS; ค่า avgFps เป็น null |
| จะแก้ผลตรวจจับอย่างไร? | ในหน้าทบทวนผล ให้เลือกวัตถุแล้วกำหนด accepted, rejected หรือ corrected; การแก้ class ต้องเลือก Dataset class ที่มีอยู่ |
| กดส่ง feedback เข้า Dataset ได้ตอนไหน? | เมื่อไม่มีวัตถุสถานะ pending แล้ว โดย accepted/corrected จะถูกส่งเป็น label/annotation ส่วน rejected จะไม่ถูกส่ง |
| ลบรูปแล้วประวัติหายไหม? | ประวัติและผล review ยังคงอยู่ แต่ไฟล์รูปถูกลบ และรูปนั้นจะส่งกลับเข้า Dataset ไม่ได้ |
| Dataset รองรับไฟล์ภาพอะไร? | JPEG, PNG และ WebP |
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

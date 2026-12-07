# Acoustic Keystroke Inference — Frontend

## Requirements
- Node.js 18+ (Node.js 20+ recommended)
- A compatible backend running at `http://localhost:5050`

## Run
```bash
npm install
npm run dev
```

Open the Vite URL shown in the terminal (the project config uses port 3000).

## Production build
```bash
npm run build
npm run preview
```

## Backend note
This archive contains only the React/Vite frontend from the supplied source. The API client expects these backend endpoints on port 5050:
- `POST /api/upload`
- `POST /api/train`
- `GET /api/train/progress` (Server-Sent Events)
- `POST /api/classify`

The backend and model are not included. The browser will need microphone permission for the live audio capture screen.

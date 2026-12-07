export interface Prediction {
  key: string;
  confidence: number; // 0-100
}

export interface KeyEvent {
  id: number;
  timestamp: number;
  top: Prediction;
  candidates: Prediction[]; // length 4, sorted by confidence desc
}

export interface WordEntry {
  id: number;
  primary: string;
  alternates: string[];
  avgConfidence: number;
}

export type Screen = 'landing' | 'upload' | 'training' | 'prediction';

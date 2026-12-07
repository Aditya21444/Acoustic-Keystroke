import { useState } from 'react';
import type { Screen } from './lib/types';
import { Landing } from './screens/Landing';
import { Upload } from './screens/Upload';
import { Training } from './screens/Training';
import { Prediction } from './screens/Prediction';

export default function App() {
  const [screen, setScreen] = useState<Screen>('landing');

  switch (screen) {
    case 'landing':
      return <Landing onBegin={() => setScreen('upload')} />;
    case 'upload':
      return <Upload onDone={() => setScreen('training')} />;
    case 'training':
      return <Training onDone={() => setScreen('prediction')} />;
    case 'prediction':
      return <Prediction />;
  }
}

# Copyright 2026 The MSEB Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the Sarj STT API-based encoder."""

import dataclasses
import io
import json
import os
import pathlib
import tempfile
from unittest import mock

from absl.testing import absltest
from mseb import types
from mseb import utils
from mseb.encoders import sarj_s2t_encoder
from openai.types.audio.transcription import Transcription
import soundfile


class SarjSpeechToTextEncoderTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    testdata_path = os.path.join(
        pathlib.Path(os.path.abspath(__file__)).parent.parent, 'testdata'
    )
    with open(os.path.join(testdata_path, 'roses-are.wav'), 'rb') as f:
      samples, sample_rate = utils.wav_bytes_to_waveform(f.read())
    self.test_sound = types.Sound(
        waveform=samples,  # pyrefly: ignore[bad-argument-type]
        context=types.SoundContextParams(
            id='test',
            sample_rate=sample_rate,
            length=len(samples),
            language='ar_x_gulf',
            waveform_start_second=0.0,
            waveform_end_second=len(samples) / sample_rate,
        ),
    )

  def _encoder(self, **kwargs):
    enc = sarj_s2t_encoder.SarjSpeechToTextEncoder(
        api_key='mock_api_key', wait_time=0.0, **kwargs
    )
    enc._client = mock.MagicMock()  # pylint: disable=protected-access
    enc._client.audio.transcriptions.create.return_value = Transcription(  # pylint: disable=protected-access
        text='Roses are red.', usage=None
    )
    return enc

  def _create_kwargs(self, enc):
    create = enc._client.audio.transcriptions.create  # pylint: disable=protected-access
    create.assert_called_once()
    return create.call_args.kwargs

  def test_encode_arabic_without_language_hint(self):
    enc = self._encoder()
    enc.setup()
    outputs = enc.encode([self.test_sound])
    self.assertLen(outputs, 1)
    output = outputs[0]
    assert isinstance(output, types.SoundEmbedding)
    self.assertEqual(str(output.embedding[0]), 'Roses are red.')
    self.assertEqual(output.timestamps.shape, (1, 2))
    self.assertEqual(output.context.id, 'test')
    kwargs = self._create_kwargs(enc)
    self.assertEqual(kwargs['model'], 'sarj-stt-v2')
    self.assertNotIn('language', kwargs)
    name, wav_bytes, mime = kwargs['file']
    self.assertEqual((name, mime), ('audio.wav', 'audio/wav'))
    info = soundfile.info(io.BytesIO(wav_bytes))
    self.assertEqual(info.samplerate, 16000)
    self.assertEqual(info.channels, 1)

  def test_encode_urdu_sends_language_hint(self):
    enc = self._encoder()
    enc.setup()
    sound = types.Sound(
        waveform=self.test_sound.waveform,
        context=dataclasses.replace(self.test_sound.context, language='ur_pk'),
    )
    enc.encode([sound])
    self.assertEqual(self._create_kwargs(enc)['language'], 'ur')

  def test_failed_requests_return_no_response(self):
    enc = self._encoder(max_num_retry=2)
    enc.setup()
    create = enc._client.audio.transcriptions.create  # pylint: disable=protected-access
    create.side_effect = RuntimeError('boom')
    outputs = enc.encode([self.test_sound])
    self.assertEqual(create.call_count, 2)
    self.assertEqual(str(outputs[0].embedding[0]), types.LLM_NO_RESPONSE_STR)

  def test_transcript_log(self):
    with tempfile.TemporaryDirectory() as tmp:
      log_path = os.path.join(tmp, 'log.jsonl')
      enc = self._encoder(transcript_log_path=log_path)
      enc.setup()
      enc.encode([self.test_sound])
      with open(log_path) as f:
        record = json.loads(f.readline())
    self.assertEqual(
        record, {'utt_id': 'test', 'language': None, 'text': 'Roses are red.'}
    )


if __name__ == '__main__':
  absltest.main()

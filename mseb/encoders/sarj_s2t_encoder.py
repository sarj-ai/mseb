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

"""Speech-to-text encoder for the Sarj STT v2 API (OpenAI-compatible route).

The Sarj API (https://sarj.ai) serves `POST /openai/v1/audio/transcriptions`
with the OpenAI multipart schema (`file`, `model`, optional `language`). Arabic
is auto-detected; other languages (e.g. Urdu) need an explicit `language` hint.
"""

import io
import json
import threading
import time
from typing import Sequence

from absl import logging
from mseb import encoder
from mseb import types
import numpy as np
import soundfile

DEFAULT_SERVER_URL = 'https://sarj-stt-v2.sarj.ai/openai/v1'
DEFAULT_MODEL_NAME = 'sarj-stt-v2'
# ISO-639-1 codes sent as the API `language` hint. Arabic is omitted on
# purpose: the model auto-detects Arabic dialects and the hint is not needed.
DEFAULT_LANGUAGE_HINTS = ('ur',)
_TARGET_SAMPLE_RATE = 16000


class SarjSpeechToTextEncoder(encoder.MultiModalEncoder):
  """Encode speech as text using the Sarj STT v2 transcription API."""

  def __init__(
      self,
      api_key: str,
      model_name: str = DEFAULT_MODEL_NAME,
      server_url: str = DEFAULT_SERVER_URL,
      language_hints: Sequence[str] = DEFAULT_LANGUAGE_HINTS,
      max_num_retry: int = 6,
      wait_time: float = 2.0,
      timeout: float = 120.0,
      transcript_log_path: str | None = None,
  ):
    """Initializes the Sarj speech-to-text encoder.

    Args:
      api_key: API key for the Sarj STT API.
      model_name: Sarj STT model name.
      server_url: Base URL of the OpenAI-compatible Sarj STT route.
      language_hints: ISO-639-1 language codes for which the input locale's
        language is sent as the API `language` hint. Other languages are sent
        without a hint (auto-detect).
      max_num_retry: Maximum number of attempts per utterance.
      wait_time: Base wait time in seconds between attempts (exponential).
      timeout: Per-request timeout in seconds.
      transcript_log_path: Optional JSONL path; when set, every transcript is
        appended as `{"utt_id", "language", "text"}` for auditing.
    """
    super().__init__()
    self._api_key = api_key
    self._model_name = model_name
    self._server_url = server_url
    self._language_hints = tuple(language_hints)
    self._max_try = max_num_retry
    self._wait_time = wait_time
    self._timeout = timeout
    self._transcript_log_path = transcript_log_path
    self._log_lock = threading.Lock()
    self._client = None

  def _setup(self):
    """Creates the OpenAI-compatible HTTP client."""
    if self._client is None:
      import openai  # pylint: disable=g-import-not-at-top

      self._client = openai.OpenAI(
          api_key=self._api_key,
          base_url=self._server_url,
          timeout=self._timeout,
          # Retries (with Retry-After) are handled in `_transcribe`.
          max_retries=0,
      )

  def _check_input_types(self, batch: Sequence[types.MultiModalObject]) -> None:
    if not all(isinstance(x, types.Sound) for x in batch):
      raise ValueError(
          'SarjSpeechToTextEncoder only supports a batch of all Sound inputs.'
      )

  def _language_hint(self, sound: types.Sound) -> str | None:
    if not sound.context.language:
      return None
    language = sound.context.language.replace('-', '_').split('_')[0].lower()
    return language if language in self._language_hints else None

  def _transcribe(self, wav_bytes: bytes, language: str | None) -> str | None:
    """Calls the API with retries; returns None if every attempt failed."""
    assert self._client is not None
    kwargs = {'language': language} if language else {}
    for n_try in range(self._max_try):
      wait = self._wait_time * 2**n_try
      try:
        result = self._client.audio.transcriptions.create(
            model=self._model_name,
            file=('audio.wav', wav_bytes, 'audio/wav'),
            response_format='json',
            **kwargs,
        )
        return result.text
      except Exception as e:  # pylint: disable=broad-exception-caught
        response = getattr(e, 'response', None)
        retry_after = None
        if response is not None:
          retry_after = response.headers.get('retry-after')
        if retry_after:
          try:
            wait = max(wait, float(retry_after))
          except ValueError:
            pass
        logging.warning(
            'Sarj STT attempt %d failed (%r); retrying in %.1fs',
            n_try,
            e,
            wait,
        )
        time.sleep(wait)
    return None

  def _encode(
      self,
      batch: Sequence[types.MultiModalObject],
  ) -> Sequence[types.SoundEmbedding]:
    """Transcribes a batch of sounds, one API request per sound."""
    outputs = []
    for example in batch:
      assert isinstance(example, types.Sound)
      outputs.append(self._encode_sound(example))
    return outputs

  def _encode_sound(self, sound: types.Sound) -> types.SoundEmbedding:
    sound = encoder.resample_sound(sound, _TARGET_SAMPLE_RATE)
    wav_file = io.BytesIO()
    soundfile.write(
        wav_file,
        np.asarray(sound.waveform, dtype=np.float32),
        _TARGET_SAMPLE_RATE,
        format='WAV',
        subtype='PCM_16',
    )
    language = self._language_hint(sound)
    text = self._transcribe(wav_file.getvalue(), language)
    if text is None:
      text = types.LLM_NO_RESPONSE_STR
    if self._transcript_log_path:
      with self._log_lock:
        with open(self._transcript_log_path, 'a', encoding='utf-8') as f:
          f.write(
              json.dumps(
                  {
                      'utt_id': sound.context.id,
                      'language': language,
                      'text': text,
                  },
                  ensure_ascii=False,
              )
              + '\n'
          )
    return types.SoundEmbedding(
        embedding=np.array([text], dtype=object),
        timestamps=np.array(
            [[
                sound.context.waveform_start_second,
                sound.context.waveform_end_second,
            ]],
            dtype=float,
        ),
        context=sound.context,
    )

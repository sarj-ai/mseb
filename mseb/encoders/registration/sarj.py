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

"""Registration for Sarj STT encoders."""

import os

from absl import flags
from mseb.encoders import encoder_registry
from mseb.encoders import sarj_s2t_encoder

_SARJ_STT_API_KEY = flags.DEFINE_string(
    'sarj_stt_api_key',
    '',
    'API key for the Sarj STT API. If empty, the SARJ_STT_API_KEY environment'
    ' variable is used.',
)

_SARJ_STT_SERVER_URL = flags.DEFINE_string(
    'sarj_stt_server_url',
    sarj_s2t_encoder.DEFAULT_SERVER_URL,
    'Base URL of the OpenAI-compatible Sarj STT route.',
)

_SARJ_STT_TRANSCRIPT_LOG = flags.DEFINE_string(
    'sarj_stt_transcript_log',
    None,
    'Optional JSONL path to which every Sarj STT transcript is appended.',
)

encoder_registry.register_encoder(
    encoder_registry.EncoderMetadata(
        name='sarj_stt_v2',
        encoder=sarj_s2t_encoder.SarjSpeechToTextEncoder,
        params=lambda: dict(
            api_key=(
                _SARJ_STT_API_KEY.value or os.environ.get('SARJ_STT_API_KEY')
            ),
            model_name='sarj-stt-v2',
            server_url=_SARJ_STT_SERVER_URL.value,
            transcript_log_path=_SARJ_STT_TRANSCRIPT_LOG.value,
        ),
        url='https://sarj.ai/blog/sarj-speech-models',
        base_model='sarj',
    )
)

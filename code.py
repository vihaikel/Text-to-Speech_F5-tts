import os
from f5_tts.api import F5TTS

## CONFIG
MODEL = "E2TTS_Base"

## REFERENSI AUDIO
REFERENCE_AUDIO = "audio/test.wav"

## REFERENCE TEXT
REFERENCE_TEXT = """
Latihan bikin project text to speech
"""

GENERATE_TEXT = """
perut agus sakit karena lapar, bu
"""

# Membuat folder output
os.makedirs("output", exist_ok=True)

# load model
tts = F5TTS(
    model=MODEL,
    device='cuda'
)

# generate speech
wav, sr, speech = tts.infer(
    ref_file=REFERENCE_AUDIO,
    ref_text=REFERENCE_TEXT,
    gen_text=GENERATE_TEXT,
    nfe_step=48,
    speed=0.5,
    file_wave="output/output1.wav"
)

print("audio berhasil dibuat!")
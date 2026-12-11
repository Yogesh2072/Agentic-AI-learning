import asyncio

from dotenv import load_dotenv

import speech_recognition as sr
from openai import OpenAI
from openai.helpers import LocalAudioPlayer

from openai import AsyncOpenAI

load_dotenv()

client = OpenAI()

async def tts(speech: str):
    # Create the async client inside the coroutine: each asyncio.run() call makes a
    # new event loop, and a client created once at module level would keep reusing
    # connections bound to the previous (closed) loop -> "Event loop is closed".
    async with AsyncOpenAI() as async_client:
        async with async_client.audio.speech.with_streaming_response.create(
            model="gpt-4o-mini-tts",
            voice="coral",
            instructions="Always speak in cheerfull manner with full of delight and happy",
            input=speech,
            response_format="pcm",
        ) as response:
            #Even though your code used with_streaming_response, the player stored every byte
            # and started the speaker only once the download had finished. The network streamed, but playback didn't.
            await LocalAudioPlayer().play(response)
        

def main():
    r = sr.Recognizer() # Speech to Text

    # sr.Microphone() is a class provided by the SpeechRecognition library that allows you to access and use the microphone on your computer for capturing audio input.
    # It provides a convenient way to work with audio data from the microphone, enabling you to perform speech recognition tasks.
    with sr.Microphone() as source: # Mic Access
        r.adjust_for_ambient_noise(source)
        r.pause_threshold = 2

        SYSTEM_PROMPT = f"""
                You're an expert voice agent. You are given the transcript of what
                user has said using voice.
                You need to output as if you are an voice agent and whatever you speak
                will be converted back to audio using AI and played back to user.
            """

        messages = [
            { "role": "system", "content": SYSTEM_PROMPT },
        ]

        while True:

            print("Speak Something...")
            audio = r.listen(source)

            print("Processing Audio... (STT)")
            try:
                stt = r.recognize_google(audio)
            except sr.UnknownValueError:
                # Silence, background noise, or unclear speech - just listen again
                print("Sorry, I didn't catch that. Please try again.")
                continue
            except sr.RequestError as e:
                # Network problem or Google's free STT endpoint unavailable
                print("Speech service error:", e)
                continue

            print("You Said:", stt)

            messages.append({ "role": "user", "content": stt })

            response = client.chat.completions.create(
                model="gpt-4.1-mini",
                messages=messages
            )

            ai_reply = response.choices[0].message.content
            # Keep the assistant's reply in history so the conversation has context
            messages.append({ "role": "assistant", "content": ai_reply })

            print("AI Response", ai_reply)
            # So asyncio.run(tts(...)) means "run this async function from normal code and wait until it's done.
            asyncio.run(tts(speech=ai_reply))

# Only start the mic loop when this file is run directly (python -m voice_agent.main),
# not when another module does `from voice_agent.main import tts`.
if __name__ == "__main__":
    main()
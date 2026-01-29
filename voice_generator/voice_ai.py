import os
from TTS.api import TTS

def generate_dynamic_audio(count):
    # Configuration
    model_name = "tts_models/en/jenny/jenny"
    save_path = r"C:\Users\Abhey Dev\Desktop\Audio"
    
    # 1. Define your Phrase Bank here
    phrases = [
        "Hello boss, how are you?",
        "I am good, how about you Jack?",
        "The weather seems quite pleasant for data processing today.",
        "System check complete, all circuits are functioning within normal parameters.",
        "I am ready for your next command.",
        "Generating unique audio content as requested.",
        "Logic dictates that this is a very efficient way to spend time.",
        "Processing complete. Shall we proceed to the next task?"
    ]
    
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    try:
        print("Loading TTS model (this may take a moment)...")
        tts = TTS(model_name=model_name, progress_bar=False, gpu=False)
        
        for i in range(count):
            # 2. Select a phrase using the modulo operator (%) 
            # This allows the script to loop through the list if 'count' is higher than phrase length
            current_phrase = phrases[i % len(phrases)]
            
            filename = f"audio_file_{i+1}.wav"
            full_path = os.path.join(save_path, filename)
            
            print(f"[{i+1}/{count}] Speaking: '{current_phrase}' -> {filename}")
            tts.tts_to_file(text=current_phrase, file_path=full_path)
            
        print(f"\nSuccess! Files are waiting for you at: {save_path}")
        
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    user_input = input("Enter the number of unique audio files to generate: ")
    
    if user_input.isdigit():
        num_files = int(user_input)
        generate_dynamic_audio(num_files)
    else:
        print("Please enter a valid number.")
"""Deploy and run F5-TTS on AutoDL GPU instance via SSH."""
import paramiko, os, sys, time, io

HOST = "connect.westd.seetacloud.com"
PORT = 41433
USER = "root"
PASSWORD = "TC5w4AwE0f5V"

PROJECT = r"D:\projects\douyin-celebrity-qa"
REF_DIR = os.path.join(PROJECT, "models", "reference")
SYNTH_SCRIPT = os.path.join(PROJECT, "scripts", "synthesis_gpu.py")

# These will be set dynamically
DIALOGUE_PATH = None
TOPIC_SLUG = None


def ssh_connect():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, port=PORT, username=USER, password=PASSWORD, timeout=30)
    print(f"Connected to {HOST}:{PORT}")
    return client


def run_ssh(client, cmd, timeout=300):
    """Run command and stream output."""
    print(f"\n$ {cmd}")
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode(errors="replace")
    err = stderr.read().decode(errors="replace")
    if out:
        print(out.strip())
    if err:
        print(err.strip(), file=sys.stderr)
    return out, err


def sftp_upload(client, local_path, remote_path):
    """Upload a file via SFTP."""
    sftp = client.open_sftp()
    sftp.put(local_path, remote_path)
    sftp.close()
    size_mb = os.path.getsize(local_path) / 1024 / 1024
    print(f"  Uploaded: {os.path.basename(local_path)} ({size_mb:.1f}MB) -> {remote_path}")


def main():
    global DIALOGUE_PATH, TOPIC_SLUG

    # Find dialogue JSON
    temp_dir = os.path.join(PROJECT, "temp")
    dialogues = []
    if os.path.isdir(temp_dir):
        for root, dirs, files in os.walk(temp_dir):
            for f in files:
                if f == "dialogue.json":
                    dialogues.append(os.path.join(root, f))

    if not dialogues:
        print("No dialogue.json found in temp/", file=sys.stderr)
        return

    # Use the most recent dialogue
    dialogues.sort(key=os.path.getmtime, reverse=True)
    DIALOGUE_PATH = dialogues[0]
    TOPIC_SLUG = os.path.basename(os.path.dirname(DIALOGUE_PATH))
    print(f"Using: {DIALOGUE_PATH}")
    print(f"Topic: {TOPIC_SLUG}")

    # Connect
    client = ssh_connect()

    try:
        # 1. Check GPU
        print("\n=== GPU Check ===")
        run_ssh(client, "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")

        # 2. Install deps
        print("\n=== Installing Dependencies ===")
        run_ssh(client, "pip install f5-tts soundfile numpy hydra-core omegaconf -q", timeout=300)

        # 3. Create directories
        run_ssh(client, "mkdir -p ~/celebrity-qa/models/reference ~/celebrity-qa/temp ~/f5-tts-models/vocos-mel-24khz")

        # 4. Download model + vocoder
        print("\n=== Downloading F5-TTS Model ===")
        run_ssh(client, """
export HF_ENDPOINT=https://hf-mirror.com
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('SWivid/F5-TTS', local_dir='/root/f5-tts-models/F5TTS_v1_Base', allow_patterns=['F5TTS_v1_Base/*'])
print('Model download complete')
"
""", timeout=600)

        # 5. Upload reference audio
        print("\n=== Uploading Reference Audio ===")
        sftp = client.open_sftp()
        for fname in os.listdir(REF_DIR):
            if fname.endswith('.wav'):
                local = os.path.join(REF_DIR, fname)
                remote = f"/root/celebrity-qa/models/reference/{fname}"
                sftp.put(local, remote)
                print(f"  -> {fname}")
        sftp.close()

        # 6. Upload dialogue
        sftp = client.open_sftp()
        remote_dialogue = f"/root/celebrity-qa/temp/{TOPIC_SLUG}/dialogue.json"
        try:
            sftp.mkdir(os.path.dirname(remote_dialogue))
        except:
            pass
        sftp.put(DIALOGUE_PATH, remote_dialogue)
        sftp.close()
        print(f"  -> dialogue.json -> {remote_dialogue}")

        # 7. Upload synthesis script
        sftp = client.open_sftp()
        sftp.put(SYNTH_SCRIPT, "/root/synthesis_gpu.py")
        sftp.close()
        print(f"  -> synthesis_gpu.py")

        # 8. Run synthesis
        print(f"\n=== Running F5-TTS Synthesis (nfe=32) ===")
        run_ssh(client,
            f"python3 /root/synthesis_gpu.py /root/celebrity-qa/temp/{TOPIC_SLUG}/dialogue.json {TOPIC_SLUG} --device cuda --nfe 32",
            timeout=3600
        )

        # 9. List output
        print("\n=== Output ===")
        run_ssh(client, f"ls -la /root/celebrity-qa/temp/{TOPIC_SLUG}/audio/")

        # 10. Download results
        print("\n=== Downloading Results ===")
        local_out = os.path.join(PROJECT, "temp", TOPIC_SLUG, "audio")
        os.makedirs(local_out, exist_ok=True)
        sftp = client.open_sftp()
        remote_audio = f"/root/celebrity-qa/temp/{TOPIC_SLUG}/audio"
        try:
            for f in sftp.listdir(remote_audio):
                if f.endswith('.wav'):
                    sftp.get(f"{remote_audio}/{f}", os.path.join(local_out, f))
                    print(f"  <- {f}")
        except Exception as e:
            print(f"  List error: {e}")
        sftp.close()

        print(f"\nDone! Audio saved to: {local_out}")

    finally:
        client.close()


if __name__ == "__main__":
    main()

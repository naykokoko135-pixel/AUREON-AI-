# Setup & API Keys Guide (Free / No Credit Card)

## 1. System Prerequisites
- Python 3.11+
- `ffmpeg` and `ffprobe`
- `Noto Sans Myanmar` font (`/usr/share/fonts/truetype/noto/NotoSansMyanmar-Regular.ttf`)

On Debian/Ubuntu:
```bash
sudo apt-get update && sudo apt-get install -y ffmpeg fonts-noto-core fonts-noto-extra fontconfig
fc-cache -f -v
```

## 2. Where to Put API Keys
Copy `.env.example` to `.env` (for local/Docker) or add them in **Render Dashboard → Environment → Environment Variables**:

| Variable | Provider | Free / No Credit Card Source | Required? |
| :--- | :--- | :--- | :--- |
| `ADMIN_USERNAME` / `ADMIN_PASSWORD` | Local Auth | Choose your own strong credentials | Yes (Production) |
| `API_SECRET_KEY` | Local Auth | 64-char random hex (`openssl rand -hex 32`) | Yes (Production) |
| `GEMINI_API_KEY` | Google AI Studio | Free tier without credit card | Recommended (1st) |
| `DEEPSEEK_API_KEY` | DeepSeek Platform | Free starter quota | Optional (2nd failover) |
| `GROQ_API_KEY` | GroqCloud | Free tier without credit card | Optional (3rd failover) |
| `HUGGINGFACE_API_KEY` | Hugging Face | Free Inference API token | Optional (4th failover) |
| `MYVOICE_API_URL` / `MYVOICE_API_KEY` | myvoice Burmese TTS | Your `myvoice` endpoint & key | Optional (local fallback exists) |
| `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` | Telegram `@BotFather` | Free | Optional (for bot & alerts) |

**Security rule:** Never commit `.env` or paste secrets into chat or source code.

## 3. One-Click Deploy on Render
1. Push this repository to GitHub.
2. Click the **Deploy to Render** button in `README.md` (uses `render.yaml`, free Docker plan, `/health` check).
3. Enter your optional API keys in Render's Environment tab.

from pathlib import Path
from dotenv import load_dotenv

# Load .env into os.environ before any test module is collected,
# so _has_api_keys() and Settings() both see the real values.
load_dotenv(Path(__file__).parent / ".env")

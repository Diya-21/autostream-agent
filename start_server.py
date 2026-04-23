import uvicorn
import logging
from colorama import init, Fore, Style

init(autoreset=True)

if __name__ == "__main__":
    print(f"\n{Fore.CYAN}={'='*60}")
    print(f"{Fore.WHITE} 🎬 Starting AutoStream AI Web Server...")
    print(f"{Fore.YELLOW} ⏳ Please wait ~10-15 seconds for the local embeddings model to load into memory.")
    print(f"{Fore.CYAN}={'='*60}\n")
    
    # Run the server
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True, log_level="info")

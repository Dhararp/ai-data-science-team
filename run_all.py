import subprocess
import os
import sys
import time

# ROOT DIRECTORY OF THE PROJECT
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# LIST OF APPS TO RUN
APPS = [
    {
        "name": "📊 EDA Copilot",
        "path": "apps/exploratory-copilot-app/app.py",
        "port": 8501
    },
    {
        "name": "🐼 Pandas Analyst",
        "path": "apps/pandas-data-analyst-app/app.py",
        "port": 8502
    },
    {
        "name": "🗃️ SQL Agent",
        "path": "apps/sql-database-agent-app/app.py",
        "port": 8503
    },
    {
        "name": "⚙️ AI Pipeline Studio",
        "path": "apps/ai-pipeline-studio-app/app.py",
        "port": 8504
    }
]

def run_app(name, path, port):
    """Launch a Streamlit app in a subprocess."""
    print(f"🚀 Launching {name} on port {port}...")
    full_path = os.path.join(ROOT_DIR, path)
    
    # Check if file exists
    if not os.path.exists(full_path):
        print(f"❌ Error: File not found: {full_path}")
        return None

    cmd = [
        sys.executable, "-m", "streamlit", "run", 
        full_path, 
        "--server.port", str(port),
        "--server.headless", "true"
    ]
    
    return subprocess.Popen(cmd)

def main():
    print("====================================================")
    print("  AI DATA SCIENCE TEAM -- ALL-IN-ONE RUNNER")
    print("====================================================")
    
    processes = []
    
    try:
        # Launch all apps
        for app in APPS:
            proc = run_app(app["name"], app["path"], app["port"])
            if proc:
                processes.append(proc)
            time.sleep(1) # Small delay to stabilize the console
            
        print("\nAll apps are starting!")
        print("-" * 50)
        for app in APPS:
            print(f"{app['name']}: http://localhost:{app['port']}")
        print("-" * 50)
        print("\nPress Ctrl+C to stop all apps at once.\n")
        
        # Keep the main process alive
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n🛑 Stopping all apps...")
        for proc in processes:
            proc.terminate()
        sys.exit(0)

if __name__ == "__main__":
    main()

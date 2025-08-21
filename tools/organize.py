import json, time, shutil
from pathlib import Path
import typer

app = typer.Typer()

@app.command()
def ingest(src: str, scene: str = "A"):
    """
    Ingests video files from a source folder, renames them, 
    and saves them to the processed data folder with a JSON sidecar.
    """
    src_path = Path(src)
    output_path = Path("data/processed")
    output_path.mkdir(parents=True, exist_ok=True)

    typer.echo(f"Scanning source folder: {src_path}")
    
    # Use sorted() to process files in a predictable order
    files_to_process = sorted(src_path.glob("*.mp4"))
    
    if not files_to_process:
        typer.secho("No .mp4 files found in the source directory.", fg=typer.colors.RED)
        return

    for i, file_path in enumerate(files_to_process, start=1):
        timestamp = int(time.time())
        
        # Create a new, structured filename
        new_filename = output_path / f"S{scene}_T{i}_{timestamp}.mp4"
        
        # Copy the file to the new location with the new name
        shutil.copy2(file_path, new_filename)
        
        # Create and write the JSON metadata file
        metadata = {
            "scene": scene,
            "take": i,
            "timestamp": timestamp,
            "original_filename": str(file_path.name)
        }
        json_filename = new_filename.with_suffix(".json")
        json_filename.write_text(json.dumps(metadata, indent=2))
        
        typer.secho(f"Processed {file_path.name}  ->  {new_filename.name}", fg=typer.colors.GREEN)

if __name__ == "__main__":
    app()
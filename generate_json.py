import json
import os

def convert_js_to_json():
    js_path = os.path.join("web", "weights.js")
    json_path = os.path.join("web", "model_weights.json")
    
    if not os.path.exists(js_path):
        print(f"Error: {js_path} does not exist. Please train the model first.")
        return
        
    with open(js_path, "r") as f:
        content = f.read()
        
    # Remove single-line JS comments
    lines = content.splitlines()
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("//"):
            continue
        cleaned_lines.append(line)
        
    cleaned_content = "\n".join(cleaned_lines)
    
    # Remove variable declaration but keep the opening brace
    cleaned_content = cleaned_content.replace("const MODEL_WEIGHTS =", "").strip()
    
    # Add double quotes around keys to make it valid JSON
    keys = ["input_size", "hidden_size", "output_size", "W1_flat", "b1", "W2_flat", "b2"]
    for key in keys:
        cleaned_content = cleaned_content.replace(f"{key}:", f'"{key}":')
        
    # Remove trailing semicolon if present
    if cleaned_content.endswith(";"):
        cleaned_content = cleaned_content[:-1]
        
    try:
        # Validate JSON by parsing it
        data = json.loads(cleaned_content)
        # Write format-indented JSON file
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Successfully generated {json_path} from weights.js!")
    except Exception as e:
        print(f"Error converting to JSON: {e}")
        print("Raw converted string sample:")
        print(cleaned_content[:200])

if __name__ == "__main__":
    convert_js_to_json()

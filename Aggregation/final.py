import argparse
import json
import sys
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

# Try to import openai, but don't fail if not available
try:
    import openai
except ImportError:
    openai = None


def load_json_data(file_path):
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
        return data
    except Exception as e:
        print(f"Error loading JSON file: {e}")
        sys.exit(1)


def analyze_final_data(final_data):
    summary = []
    if not final_data or not isinstance(final_data, list):
        return "No final_data available for analysis."
    # Try to detect the main value/count field
    df = pd.DataFrame(final_data)
    if df.empty:
        return "final_data is empty."
    # Try to find a main value/count column
    value_cols = [col for col in df.columns if 'value' in col or 'count' in col or 'sum' in col or col.lower() == 'mainvoyage']
    if not value_cols:
        # Fallback: just describe the columns
        summary.append(f"final_data contains columns: {', '.join(df.columns)}.")
        return ' '.join(summary)
    for col in value_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            top_row = df.sort_values(col, ascending=False).iloc[0]
            nonzero = df[df[col] > 0]
            zero = df[df[col] == 0]
            # Try to get a name/id column for reporting
            name_col = None
            for candidate in ['name', 'MainVessel', 'loadcountry', 'id']:
                if candidate in df.columns:
                    name_col = candidate
                    break
            if name_col:
                zero_names = ', '.join(zero[name_col].astype(str)) if not zero.empty else 'None'
                top_name = str(top_row[name_col])
            else:
                zero_names = 'None'
                top_name = 'N/A'
            summary.append(
                f"For '{col}': highest is '{top_name}' with {top_row[col]}. "
                f"Nonzero entries: {len(nonzero)}/{len(df)}. "
                f"Zero entries: {zero_names}."
            )
    return ' '.join(summary)


def analyze_num_stats(num_stats):
    if not num_stats or not isinstance(num_stats, dict):
        return "No num_stats available for analysis."
    summary = []
    for key in num_stats:
        if key in ['mean', 'std', 'min', 'max', 'sum', 'count', '50%', '25%', '75%']:
            for stat_key, value in num_stats[key].items():
                if isinstance(value, (int, float)):
                    summary.append(f"{key} of {stat_key}: {value}")
    if summary:
        return ' | '.join(summary)
    return "num_stats present but not in expected format."


def analyze_ml_outliers(final_data):
    if not final_data or not isinstance(final_data, list):
        return None
    df = pd.DataFrame(final_data)
    # Try to find a main value/count column
    value_cols = [col for col in df.columns if 'value' in col or 'count' in col or 'sum' in col or col.lower() == 'mainvoyage']
    if not value_cols:
        return None
    outlier_summaries = []
    for col in value_cols:
        if pd.api.types.is_numeric_dtype(df[col]) and len(df) > 2:
            try:
                iso = IsolationForest(contamination=0.15, random_state=42)  # type: ignore
                outliers = iso.fit_predict(df[[col]])
                outlier_names = df.loc[outliers == -1, df.columns[0]].astype(str).tolist()
                if outlier_names:
                    outlier_summaries.append(f"Potential outliers in '{col}': {', '.join(outlier_names)}.")
            except Exception:
                continue
    return ' '.join(outlier_summaries) if outlier_summaries else None


def analyze_other_arrays(data):
    summary = []
    for key in ['sales', 'prices']:
        arr = np.array(data.get(key, []))
        if arr.size > 0:
            if key == 'sales':
                trend = 'increasing' if np.all(np.diff(arr) > 0) else 'not strictly increasing'
                summary.append(f"Sales data: {arr.tolist()} (trend: {trend}).")
            elif key == 'prices':
                avg = np.mean(arr)
                summary.append(f"Average price: {avg:.2f}.")
    return ' '.join(summary)


def llm_generate_summary(prompt, model="gpt-3.5-turbo", business_insight=True):
    api_key = os.environ.get("OPENAI_API_KEY")
    if not openai or not api_key:
        return None
    try:
        client = openai.OpenAI(api_key=api_key)
        system_message = (
            "You are a senior data analyst. Given the following extracted data and statistics, generate a concise, insightful, and business-oriented summary paragraph for a business user. "
            "Compare groups or categories, highlight the largest and smallest, and suggest what the data might mean for business strategy or segmentation. "
            "Write in a style similar to: 'Electronic Check users make up the largest group (33.6%) and show the highest adoption of services...'"
        ) if business_insight else (
            "You are a data analyst. Given the following extracted data and statistics, generate a concise, insightful, and human-like summary paragraph for a business user."
        )
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": prompt}
            ],
            max_tokens=350,
            temperature=0.7
        )
        content = response.choices[0].message.content
        if content is not None:
            return content.strip()
        else:
            print("OpenAI API returned no content.")
            return None
    except Exception as e:
        print(f"OpenAI API error: {e}")
        return f"LLM summary failed: {e}"


def main():
    parser = argparse.ArgumentParser(description='Mini Data Analyzer: Analyze aggregated chart data from a JSON file and generate insights.')
    parser.add_argument('json_file', type=str, nargs='?', help='Path to the JSON file containing aggregated data')
    parser.add_argument('--business-insight', action='store_true', help='Generate a business-insightful, comparative summary (LLM only)')
    args = parser.parse_args()

    # Prompt for file path if not provided
    json_file = args.json_file
    if not json_file:
        json_file = input('Enter the path to the JSON file you want to analyze: ').strip()

    data = load_json_data(json_file)
    summary_parts = []

    # Try to find the main data section
    main_data = data.get('data', [{}])[0] if isinstance(data.get('data', []), list) and data.get('data', []) else data

    # Analyze final_data
    final_data = main_data.get('final_data', None)
    summary_parts.append(analyze_final_data(final_data))

    # Analyze num_stats
    num_stats = main_data.get('num_stats', None)
    summary_parts.append(analyze_num_stats(num_stats))

    # ML-based outlier detection
    ml_outlier_summary = analyze_ml_outliers(final_data)
    if ml_outlier_summary:
        summary_parts.append(ml_outlier_summary)

    # Analyze other arrays (sales, prices, etc.)
    summary_parts.append(analyze_other_arrays(data))

    # Fallback: if nothing meaningful, describe the keys
    if not any(summary_parts):
        summary_parts.append(f"Top-level keys in data: {', '.join(data.keys())}")

    # Prepare prompt for LLM
    prompt = f"Data file: {json_file}\n" + '\n'.join([s for s in summary_parts if s and s.strip()])

    if args.business_insight:
        llm_summary = llm_generate_summary(prompt, business_insight=args.business_insight)
        if llm_summary and not llm_summary.startswith("LLM summary failed:"):
            print("\n--- Data Analysis Summary ---\n")
            print(llm_summary)
            # Write summary to a new text file in the same folder as the JSON file
            json_dir = os.path.dirname(os.path.abspath(json_file))
            json_base = os.path.splitext(os.path.basename(json_file))[0]
            summary_path = os.path.join(json_dir, f"summary_{json_base}.txt")
            with open(summary_path, 'w', encoding='utf-8') as f:
                f.write(llm_summary)
            print(f"\nSummary written to: {summary_path}")
            return
        else:
            print("\n[OpenAI API Error] Could not generate summary.")
            print("You may have exceeded your OpenAI API quota or encountered another error.")
            return
    else:
        print("\n--- Data Analysis Summary ---\n")
        print(' '.join([s for s in summary_parts if s and s.strip()]))


if __name__ == "__main__":
    main()

import os
import pandas as pd

def process_kaggle_data():
    data_dir = "./data/archive"
    output_file = "master_dataset.csv"
    
    print("Loading datasets (deliveries.csv & matches.csv)...")
    
    try:
        deliveries = pd.read_csv(os.path.join(data_dir, "deliveries.csv"))
        matches = pd.read_csv(os.path.join(data_dir, "matches.csv"))
    except FileNotFoundError:
        print("Error: Files nahi mili! Check karein ki 'deliveries.csv' aur 'matches.csv' data/archive ke andar hain.")
        return

    # ID columns check aur rename
    if 'match_id' not in deliveries.columns and 'id' in deliveries.columns:
        deliveries.rename(columns={'id': 'match_id'}, inplace=True)
    if 'id' in matches.columns:
        matches.rename(columns={'id': 'match_id'}, inplace=True)

    # Inning column check (shyad inning ho ya innings)
    inning_col = 'inning' if 'inning' in deliveries.columns else 'innings'
    
    print("Filtering first innings...")
    df = deliveries[deliveries[inning_col] == 1].copy()
    
    # Over aur ball column names dynamically find karein
    over_col = 'over' if 'over' in df.columns else 'overs'
    ball_col = 'ball' if 'ball' in df.columns else 'balls'
    runs_col = 'total_runs' if 'total_runs' in df.columns else ('runs_off_bat' if 'runs_off_bat' in df.columns else df.columns[4])

    df = df.sort_values(by=['match_id', over_col, ball_col])

    print("Calculating rolling match statistics...")
    df['current_score'] = df.groupby('match_id')[runs_col].cumsum()
    
    # Wickets calculation
    if 'is_wicket' in df.columns:
        df['wickets_fallen'] = df.groupby('match_id')['is_wicket'].cumsum()
    elif 'player_dismissed' in df.columns:
        df['wickets_fallen'] = df['player_dismissed'].notna().astype(int).groupby(df['match_id']).cumsum()
    else:
        df['wickets_fallen'] = 0

    df['overs_completed'] = df[over_col] + (df[ball_col] / 6)

    # Rolling calculations
    df['runs_last_5_overs'] = df.groupby('match_id')[runs_col].rolling(window=30, min_periods=1).sum().reset_index(0, drop=True)
    
    if 'is_wicket' in df.columns:
        df['wickets_last_5_overs'] = df.groupby('match_id')['is_wicket'].rolling(window=30, min_periods=1).sum().reset_index(0, drop=True)
    elif 'player_dismissed' in df.columns:
        df['is_w'] = df['player_dismissed'].notna().astype(int)
        df['wickets_last_5_overs'] = df.groupby('match_id')['is_w'].rolling(window=30, min_periods=1).sum().reset_index(0, drop=True)
    else:
        df['wickets_last_5_overs'] = 0

    final_scores = df.groupby('match_id')['current_score'].last().reset_index().rename(columns={'current_score': 'final_score'})
    df = df.merge(final_scores, on='match_id', how='left')

    print("Merging match metadata...")
    # Dynamic Column Matcher for Teams and Venue
    batting_team_col = 'batting_team' if 'batting_team' in df.columns else ('team1' if 'team1' in matches.columns else None)
    bowling_team_col = 'bowling_team' if 'bowling_team' in df.columns else ('team2' if 'team2' in matches.columns else None)
    venue_col = 'venue' if 'venue' in matches.columns else matches.columns[3]

    # Agar deliveries me teams nahi hain toh matches se map karte hain
    if 'batting_team' not in df.columns and batting_team_col in matches.columns:
        # standard fallback merge mapping
        metadata = matches[['match_id', batting_team_col, bowling_team_col, venue_col]].rename(
            columns={batting_team_col: 'batting_team', bowling_team_col: 'bowling_team', venue_col: 'venue'}
        )
        final_df = df.merge(metadata, on='match_id', how='inner')
    else:
        # Agar deliveries me pehle se batting_team ka column majood hai
        metadata = matches[['match_id', venue_col]].rename(columns={venue_col: 'venue'})
        final_df = df.merge(metadata, on='match_id', how='inner')
        if 'batting_team' not in final_df.columns:
            final_df['batting_team'] = "Unknown Team"
        if 'bowling_team' not in final_df.columns:
            final_df['bowling_team'] = "Unknown Team"

    features = [
        'batting_team', 'bowling_team', 'venue', 'current_score', 
        'wickets_fallen', 'overs_completed', 'runs_last_5_overs', 
        'wickets_last_5_overs', 'final_score'
    ]
    
    final_df = final_df[features]
    final_df = final_df[final_df['overs_completed'] >= 5.0]

    final_df.to_csv(output_file, index=False)
    print(f"Zabardast! Dataset bina kisi error ke ready ho gaya hai: '{output_file}'")

if __name__ == "__main__":
    process_kaggle_data()
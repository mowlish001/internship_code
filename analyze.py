from pymongo import MongoClient
import dash
from dash import dcc, html, Input, Output,State
import dash_bootstrap_components as dbc
import plotly.express as px
import pandas as pd
import numpy as np
from dash import dcc, html
from plotly.subplots import make_subplots
import plotly.graph_objects as go
from datetime import timedelta
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
import os
import joblib
from datetime import timedelta


warnings.filterwarnings("ignore")
os.environ["LOKY_MAX_CPU_COUNT"] = "4"  

# MongoDB connection
client = MongoClient("mongodb://localhost:27017/")
db = client['IVR_DATABASE_FRESH']
collection = db['may_month_data']
data_from_mongo = list(collection.find())
df = pd.DataFrame(data_from_mongo)

# Preprocessing
def extract_lead_data_field(lead_data, field_index):
    if isinstance(lead_data, dict):
        return lead_data.get(f'field_{field_index}', '')
    return ''

df['Status'] = df['status']
df['Start Time'] = pd.to_datetime(df['start_timestamp'], errors='coerce').dt.time.astype(str)
df['End Time'] = pd.to_datetime(df['end_stamp'], errors='coerce').dt.time.astype(str)
df['Time'] = pd.to_datetime(df['time'], format='%H:%M:%S', errors='coerce')
df['date'] = pd.to_datetime(df['date'], errors='coerce')
df['Inbound Duration'] = pd.to_numeric(df['call_duration'], errors='coerce')
df['Call Duration'] = pd.to_numeric(df['ring_duration'], errors='coerce')

df['Call Duration'] = df.apply(
    lambda row: row['call_duration'] if str(row['direction']).lower() == 'inbound'
    else (row['call_duration'] if str(row['status']).lower() == 'answered' else row['ring_duration']),
    axis=1
)

df['Call ID'] = df['call_id']
df['Client Number'] = df['client_number']
df['DTMF Response'] = df['dtmf_input'].astype(str).str.strip()
df['DTMF Response'] = df['DTMF Response'].where(df['DTMF Response'].isin(['1', '2']), '')
df['DTMF Filled'] = df['DTMF Response'].apply(lambda x: x in ['1', '2'])
df['Direction'] = df['direction'].astype(str).str.strip().str.lower()
df['Campaign Name'] = df['voice_message'].astype(str).str.strip().replace('', pd.NA)
df = df[df['Campaign Name'].notna()]

df['Mapped State'] = df.apply(lambda row: extract_lead_data_field(row.get('lead_data', {}), 5).title().strip(), axis=1)
df['Mapped District'] = df.apply(lambda row: extract_lead_data_field(row.get('lead_data', {}), 6).title().strip(), axis=1)
df['Mapped Taluk'] = df.apply(lambda row: extract_lead_data_field(row.get('lead_data', {}), 7).title().strip(), axis=1)
df['Mapped Village'] = df.apply(
    lambda row: str(extract_lead_data_field(row.get('lead_data', {}), 8)).title().strip()
    if extract_lead_data_field(row.get('lead_data', {}), 8) else '',
    axis=1
)

df.replace({
    'Mapped State': {'': pd.NA},
    'Mapped District': {'': pd.NA},
    'Mapped Taluk': {'': pd.NA},
    'Mapped Village': {'': pd.NA},
    'Campaign Name': {'': pd.NA}
}, inplace=True)


def filter_data(df, start_date, end_date,campaign,state, district, block, village):
    dff = df.copy()

    if start_date and end_date:
        dff = dff[(dff['date'] >= pd.to_datetime(start_date)) & (dff['date'] <= pd.to_datetime(end_date))]
        
    if campaign and campaign != 'All':
        dff = dff[dff['Campaign Name'] == campaign]

    if state and state != 'All':
        dff = dff[dff['Mapped State'] == state]

    if district and district != 'All':
        dff = dff[dff['Mapped District'] == district]

    if block and block != 'All':
        dff = dff[dff['Mapped Taluk'] == block]

    if village and village != 'All':
        dff = dff[dff['Mapped Village'] == village]

    return dff


def format_indian(number):
    if pd.isna(number):
        return "0"
    num_str = str(int(number))
    if len(num_str) <= 3:
        return num_str
    last_three = num_str[-3:]
    rest = num_str[:-3]
    parts = []
    while len(rest) > 2:
        parts.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.append(rest)
    return ','.join(reversed(parts)) + ',' + last_three

def generate_inbound_trigger_fig(df):
    df = df.sort_values(by=["client_number", "date", "Time"]).copy()
    df['direction'] = df['Direction'].str.lower()
    df['status'] = df['status'].str.lower()

    df['prev_direction'] = df.groupby('client_number')['direction'].shift(1)
    df['prev_status'] = df.groupby('client_number')['status'].shift(1)
    df['prev_dtmf'] = df.groupby('client_number')['dtmf_input'].shift(1).fillna('').astype(str)

    df['is_triggered'] = np.where(
        (df['direction'] == 'inbound') & (df['prev_direction'] == 'outbound'),
        1, 0
    )

    df['prev_missed'] = (df['prev_status'] == 'missed').astype(int)
    df['prev_answered'] = (df['prev_status'] == 'answered').astype(int)
    df['prev_feedback'] = ((df['prev_status'] == 'answered') & (df['prev_dtmf'].isin(['1', '2']))).astype(int)

    features = df[['prev_missed', 'prev_answered', 'prev_feedback']]
    labels = df['is_triggered']

    valid = features.notna().all(axis=1) & labels.notna()
    X = features[valid]
    y = labels[valid]

    if y.sum() == 0:
        print(" No triggered inbound calls found in data. Cannot train ML model.")
        return go.Figure()  # Only fig returned

    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42, test_size=0.2)

    model = CatBoostClassifier(iterations=200, learning_rate=0.1, depth=4, scale_pos_weight=5, verbose=0, random_state=42)
    model.fit(X_train, y_train)

    df['trigger_prob'] = model.predict_proba(features.fillna(0))[:, 1]

    missed_mask = df['prev_missed'] == 1
    answered_mask = df['prev_answered'] == 1
    feedback_mask = df['prev_feedback'] == 1

    missed_avg = df[missed_mask]['trigger_prob'].mean()
    answered_avg = df[answered_mask]['trigger_prob'].mean()
    feedback_avg = df[feedback_mask]['trigger_prob'].mean()

    missed_count = df[missed_mask & (df['is_triggered'] == 1)].shape[0]
    answered_count = df[answered_mask & (df['is_triggered'] == 1)].shape[0]
    feedback_count = df[feedback_mask & (df['is_triggered'] == 1)].shape[0]

    x_labels = ["After Missed", "After Answered", "After Feedback"]
    y_values = [missed_avg * 100, answered_avg * 100, feedback_avg * 100]
    counts = [missed_count, answered_count, feedback_count]
    colors = ["#ffc815", "#888888", "#585858"]

    fig = go.Figure(data=[
        go.Bar(
            x=x_labels,
            y=y_values,
            marker_color=colors,
            text=[f"{v:.1f}%" for v in y_values],
            textposition='auto',
            hovertemplate="<b>%{x}</b><br>Predicted Likelihood: %{y:.2f}%<br>Total Inbound Calls: %{customdata}<extra></extra>",
            customdata=counts
        )
    ])
    fig.update_layout(
        title="Likelihood of Inbound Calls After Outbound Calls",
        xaxis_title="Trigger Type",
        yaxis_title="Predicted Inbound Call Probability (%)",
        template="plotly_white"
    )

    return fig  


# --- Filter only outbound calls once ---
def get_top_answered_missed_stats(df):
    """
    Returns the top answered and missed date/hour stats from outbound calls.
    """
    outbound_df = df[df['Direction'].str.lower().str.strip() == 'outbound'].copy()

    # Answered
    answered_df = outbound_df[outbound_df['Status'].str.lower() == 'answered']
    top_date_answered = answered_df['date'].dt.date.value_counts().idxmax()
    top_date_answered_count = answered_df['date'].dt.date.value_counts().max()

    top_hour_answered = answered_df['Time'].dt.hour.value_counts().idxmax()
    top_hour_answered_count = answered_df['Time'].dt.hour.value_counts().max()

    # Missed
    missed_df = outbound_df[outbound_df['Status'].str.lower() == 'missed']
    top_date_missed = missed_df['date'].dt.date.value_counts().idxmax()
    top_date_missed_count = missed_df['date'].dt.date.value_counts().max()

    top_hour_missed = missed_df['Time'].dt.hour.value_counts().idxmax()
    top_hour_missed_count = missed_df['Time'].dt.hour.value_counts().max()

    return {
        "top_date_answered": top_date_answered,
        "top_date_answered_count": top_date_answered_count,
        "top_hour_answered": top_hour_answered,
        "top_hour_answered_count": top_hour_answered_count,
        "top_date_missed": top_date_missed,
        "top_date_missed_count": top_date_missed_count,
        "top_hour_missed": top_hour_missed,
        "top_hour_missed_count": top_hour_missed_count,
    }
def generate_forecast_summary(df, eval_days=3, forecast_days=3, model_dir='models'):
    os.makedirs(model_dir, exist_ok=True)

    df_filtered = df.copy()
    df_filtered['Status'] = df_filtered['Status'].str.lower()
    df_filtered['date'] = pd.to_datetime(df_filtered['date'])

    # Auto detect start and end date from data
    start_date = df_filtered['date'].min()
    end_date = df_filtered['date'].max()

    print(f"Using dates from {start_date.date()} to {end_date.date()}")

    # Filter by detected date range (optional, but kept for clarity)
    df_filtered = df_filtered[(df_filtered['date'] >= start_date) & (df_filtered['date'] <= end_date)]

    answered_durations = df_filtered[df_filtered['Status'] == 'answered'].groupby('date')['Call Duration'].mean()
    missed_durations = df_filtered[df_filtered['Status'] == 'missed'].groupby('date')['Call Duration'].mean()

    daily_summary = df_filtered.groupby('date').agg(
        Total_Calls=('call_id', 'count'),
        Answered_Calls=('Status', lambda x: (x == 'answered').sum()),
        Missed_Calls=('Status', lambda x: (x == 'missed').sum())
    ).reset_index()

    daily_summary['Avg_Answered_Duration'] = daily_summary['date'].map(answered_durations)
    daily_summary['Avg_Missed_Duration'] = daily_summary['date'].map(missed_durations)

    daily_summary['Answered_Rate'] = 100 * daily_summary['Answered_Calls'] / (
        daily_summary['Answered_Calls'] + daily_summary['Missed_Calls']
    )
    daily_summary['Missed_Rate'] = 100 * daily_summary['Missed_Calls'] / (
        daily_summary['Answered_Calls'] + daily_summary['Missed_Calls']
    )

    daily_summary = daily_summary.sort_values('date').reset_index(drop=True)
    features = ['Answered_Rate', 'Missed_Rate']
    predicted_rows = []

    for feature in features:
        model_path = os.path.join(model_dir, f"sarima_{feature}.joblib")
        series = daily_summary[feature].copy()
        train_series = series[:-eval_days]
        test_series = series[-eval_days:]

        if os.path.exists(model_path):
            print(f" Loading saved SARIMA model for: {feature}")
            sarima_result = joblib.load(model_path)
        else:
            try:
                print(f" Training SARIMA for: {feature}")
                model = SARIMAX(train_series, order=(1, 1, 1), seasonal_order=(1, 0, 1, 7),
                                enforce_stationarity=False, enforce_invertibility=False)
                sarima_result = model.fit(disp=False)
                joblib.dump(sarima_result, model_path)
            except:
                print(f" Failed to fit SARIMA for {feature}")
                continue

        pred_eval = sarima_result.forecast(steps=eval_days)
        mae = mean_absolute_error(test_series, pred_eval)
        rmse = np.sqrt(mean_squared_error(test_series, pred_eval))
        r2 = r2_score(test_series, pred_eval)

        print(f" {feature} - MAE: {mae:.2f}, RMSE: {rmse:.2f}, R2: {r2:.4f}")

        forecast = sarima_result.forecast(steps=forecast_days)
        last_date = daily_summary['date'].max()

        for i in range(forecast_days):
            predicted_rows.append({
                'date': last_date + timedelta(days=i+1),
                'type': 'Predicted',
                feature: forecast.iloc[i]
            })

    predicted_df = pd.DataFrame(predicted_rows)
    if not predicted_df.empty:
        predicted_df = predicted_df.groupby('date').first().reset_index()
        predicted_df['type'] = 'Predicted'
        daily_summary['type'] = 'Actual'
        combined_df = pd.concat([daily_summary, predicted_df], ignore_index=True)
    else:
        daily_summary['type'] = 'Actual'
        combined_df = daily_summary

    combined_df = combined_df.sort_values('date').reset_index(drop=True)
    figure = go.Figure([
        go.Scatter(
            x=combined_df[combined_df['type'] == 'Actual']['date'],
            y=combined_df[combined_df['type'] == 'Actual']['Answered_Rate'],  
            mode='lines+markers',
            name='Actual',
            line=dict(color='#ffc815', width=2, shape='spline'),
            hovertemplate=(
                'Date: %{x}<br>'
                'Answered: %{customdata[0]:.0f}<br>'
                'Missed: %{customdata[1]:.0f}<br>'
                'Answered Rate: %{customdata[2]:.1f}%<br>'
                'Missed Rate: %{customdata[3]:.1f}%<br>'
                'Avg Answered Duration: %{customdata[4]:.1f} sec<br>'
                'Avg Missed Duration: %{customdata[5]:.1f} sec<br>'
                '<extra></extra>'
            ),
            customdata=np.stack([
                combined_df[combined_df['type'] == 'Actual']['Answered_Calls'],
                combined_df[combined_df['type'] == 'Actual']['Missed_Calls'],
                combined_df[combined_df['type'] == 'Actual']['Answered_Rate'],
                combined_df[combined_df['type'] == 'Actual']['Missed_Rate'],
                combined_df[combined_df['type'] == 'Actual']['Avg_Answered_Duration'],
                combined_df[combined_df['type'] == 'Actual']['Avg_Missed_Duration']
            ], axis=-1)
        ),

        go.Scatter(
            x=combined_df[combined_df['type'] == 'Predicted']['date'],
            y=combined_df[combined_df['type'] == 'Predicted']['Answered_Rate'], 
            mode='lines+markers',
            name='Predicted',
            line=dict(color='#585858', width=2, shape='spline'),
            hovertemplate=(
                'Date: %{x}<br>'
                'Predicted Answered Rate: %{customdata[0]:.1f}%<br>'
                'Predicted Missed Rate: %{customdata[1]:.1f}%<br>'
                '<extra></extra>'
            ),
            customdata=np.stack([
                combined_df[combined_df['type'] == 'Predicted']['Answered_Rate'],
                combined_df[combined_df['type'] == 'Predicted']['Missed_Rate'],
                combined_df[combined_df['type'] == 'Predicted']['Avg_Answered_Duration'],
                combined_df[combined_df['type'] == 'Predicted']['Avg_Missed_Duration']
            ], axis=-1)
        )
    ]).update_layout(
        template='plotly_white',
        height=420,
        title='Outbound Calls Answered and Missed Rate (Actual vs Predicted)',
        xaxis_title='Date',
        yaxis_title='Answered Rate (%)',
        legend_title='Data Type'
    )

    return figure

def generate_call_duration_fig(df):
    answered_df = df[df['Status'].str.lower() == 'answered'].copy()

    # Answered Call Duration Buckets
    answered_df['Call Duration Bucket'] = pd.cut(
        answered_df['call_duration'],
        bins=[0, 15, 30, 60, 120, float('inf')],
        labels=['0–15s', '15–30s', '30–60s', '60–120s', '120s+']
    )
    call_duration_counts = answered_df['Call Duration Bucket'].value_counts().sort_index()

    # Feedback Call Duration Buckets
    feedback_df = answered_df[answered_df['DTMF Response'].isin(['1', '2'])].copy()
    feedback_df['Feedback Duration Bucket'] = pd.cut(
        feedback_df['call_duration'],
        bins=[0, 15, 30, 60, 120, float('inf')],
        labels=['0–15s', '15–30s', '30–60s', '60–120s', '120s+']
    )
    feedback_counts = feedback_df['Feedback Duration Bucket'].value_counts().sort_index()

    # Create Figure
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=call_duration_counts.index.astype(str),
        y=call_duration_counts.values,
        name='Answered Call Count',
        mode='lines',
        line=dict(color='#ffc815', width=3, shape='spline'),
        hovertemplate="<b>Call Duration</b>: %{x}<br>Calls: %{y}<extra></extra>"
    ))

    fig.add_trace(go.Scatter(
        x=feedback_counts.index.astype(str),
        y=feedback_counts.values,
        name='Feedback Count',
        mode='lines',
        line=dict(color='#585858', width=3, shape='spline'),
        hovertemplate="<b>Call Duration</b>: %{x}<br>Feedbacks: %{y}<extra></extra>"
    ))

    fig.update_layout(
        title="Call Duration Distribution & Feedback Count",
        template='plotly_white',
        height=400,
        margin=dict(t=60, b=40, l=40, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis=dict(title="Call Count")
    )

    return fig


def generate_ring_duration_fig(df):
    bins = [0, 15, 25, 40]
    labels = ['0–15s', '15–25s', '25–40s']

    missed_df = df[df['Status'].str.lower() == 'missed'].copy()
    answered_df = df[df['Status'].str.lower() == 'answered'].copy()

    missed_df['Ring Duration Bucket'] = pd.cut(missed_df['ring_duration'], bins=bins, labels=labels)
    answered_df['Ring Duration Bucket'] = pd.cut(answered_df['ring_duration'], bins=bins, labels=labels)

    missed_ring_counts = missed_df['Ring Duration Bucket'].value_counts().sort_index()
    answered_ring_counts = answered_df['Ring Duration Bucket'].value_counts().sort_index()

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=missed_ring_counts.index.astype(str),
        y=missed_ring_counts.values,
        name='Missed Calls',
        marker_color='#585858',
        offsetgroup=0,
        hovertemplate="<b>Ring Duration</b>: %{x}<br>Missed: %{y}<extra></extra>"
    ))

    fig.add_trace(go.Bar(
        x=answered_ring_counts.index.astype(str),
        y=answered_ring_counts.values,
        name='Answered Calls',
        marker_color='#ffc815',
        offsetgroup=1,
        hovertemplate="<b>Ring Duration</b>: %{x}<br>Answered: %{y}<extra></extra>"
    ))

    fig.update_layout(
        title="Ring Duration Distribution (Missed vs Answered)",
        template='plotly_white',
        barmode='group',
        height=400,
        margin=dict(t=60, b=40, l=40, r=20),
        yaxis=dict(title="Ring Duration Count")
    )

    return fig


def generate_farmer_cluster_pie(df):
    # Filter only outbound calls
    outbound_df = df[df['Direction'].str.lower() == 'outbound'].copy()

    # Group at farmer level
    farmer_df = outbound_df.groupby('Client Number').agg({
        'Status': lambda x: list(x),
        'DTMF Response': lambda x: list(x)
    }).reset_index()

    # Define logic for classifying farmers into 2 clusters
    def classify_farmer(statuses):
        statuses = [s.lower() for s in statuses if pd.notna(s)]

        if statuses and all(s == 'answered' for s in statuses):
            return 'Answered All Calls'
        elif statuses and all(s == 'missed' for s in statuses):
            return 'Missed All Calls'
        else:
            return None  # Mixed or other statuses

    farmer_df['Cluster'] = farmer_df['Status'].apply(classify_farmer)

    # Filter valid clusters only
    farmer_df = farmer_df[farmer_df['Cluster'].notna()]
    cluster_counts = farmer_df['Cluster'].value_counts().reset_index()
    cluster_counts.columns = ['Cluster', 'Count']

    # Plot pie chart
    cluster_fig = go.Figure(data=[
        go.Pie(
            labels=cluster_counts['Cluster'],
            values=cluster_counts['Count'],
            marker=dict(colors=['#ffc815', '#585858']),
            textinfo='label+percent',
            hoverinfo='label+value',
            hole=0.4
        )
    ])

    cluster_fig.update_layout(
        title="Farmers Answered and Missed All Calls",
        template='plotly_white',
        height=400,
        showlegend=True
    )

    return cluster_fig


def create_funnel_chart(df):
    outbound_df = df[df['Direction'].str.lower() == 'outbound']
    
    metrics = {
        "Total Farmers": outbound_df['Client Number'].nunique(),
        "Total Outbound Calls": outbound_df.shape[0],
        "Total Answered Calls": outbound_df[outbound_df['Status'].str.lower() == 'answered'].shape[0],
        "Total Missed Calls": outbound_df[outbound_df['Status'].str.lower() == 'missed'].shape[0],
        "Total Feedbacks": outbound_df[outbound_df['DTMF Response'].isin(['1', '2'])].shape[0],
        "Total Inbound Calls": df[df['Direction'].str.lower() == 'inbound'].shape[0]
    }

    labels = list(metrics.keys())
    values = list(metrics.values())
    colors = ["#ffc815","#585858",  "#6e6e6e", "#888888", "#f28e2c","#a0a0a0"]

    fig = go.Figure(go.Funnel(
        y=labels,
        x=values,
        textinfo="value+percent initial",
        marker=dict(color=colors)
    ))

    fig.update_layout(
        title="Call Engagement Overview",
        template="plotly_white",
        height=500
    )

    return fig

def generate_failed_feedback_outbound_fig(df):

    valid_inputs = ['1', '2']
    invalid_df = df[
        (df['Direction'].str.lower() == 'outbound') &
        (df['dtmf_input'].notna()) &
        (~df['dtmf_input'].isin(valid_inputs))
    ]

    failed_feedback_by_state = (
        invalid_df.groupby('Mapped State')
        .size()
        .reset_index(name='Failed Feedback Count')
    )

    # --- Preprocess failed outbound ---
    df['ring_duration'] = pd.to_numeric(df['ring_duration'], errors='coerce').fillna(0)
    not_reached_df = df[
        (df['Direction'].str.lower() == 'outbound') &
        (df['ring_duration'] == 0)
    ]

    failed_outbound_by_state = (
        not_reached_df.groupby('Mapped State')
        .size()
        .reset_index(name='Failed Outbound Count')
    )

    # --- Merge both ---
    merged = pd.merge(
        failed_feedback_by_state,
        failed_outbound_by_state,
        on='Mapped State',
        how='outer'
    ).fillna(0)

    # --- Bar Chart ---
    colors = ['#585858', '#ffc815']  # Feedback = Gray, Outbound = Yellow
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=merged['Mapped State'],
        y=merged['Failed Feedback Count'],
        name='Failed Feedback',
        marker_color=colors[0],
        text=merged['Failed Feedback Count'],
        textposition='auto'
    ))

    fig.add_trace(go.Bar(
        x=merged['Mapped State'],
        y=merged['Failed Outbound Count'],
        name='Failed Outbound',
        marker_color=colors[1],
        text=merged['Failed Outbound Count'],
        textposition='auto'
    ))

    fig.update_layout(
        barmode='group',
        title='State-wise Failed Feedback and Failed Outbound Calls',
        xaxis_title='State',
        yaxis_title='Number of Failed Calls',
        template='plotly_white',
        height=450,
        margin=dict(t=50, l=40, r=40, b=50),
        xaxis_tickangle=-30,
        showlegend=True,
        legend=dict(
            title='Failure Type',
            orientation='h',
            y=1.05,
            x=0.5,
            xanchor='center',
            font=dict(size=12)
        )
    )

    return fig


def segment_farmers_by_call_response(df):
    # Filter only outbound calls with valid dates
    outbound_df = df[df['Direction'].str.lower() == 'outbound']
    outbound_df = outbound_df[outbound_df['date'].notna()].copy()

    # Group and calculate call metrics
    daily = outbound_df.groupby('Client Number').agg(
        Total_Calls=('call_id', 'count'),
        Answered=('Status', lambda x: (x.str.lower() == 'answered').sum()),
        Missed=('Status', lambda x: (x.str.lower() == 'missed').sum()),
        Feedback=('DTMF Filled', 'sum')
    ).reset_index()

    # Compute derived rates
    daily['Answered Rate'] = daily['Answered'] / daily['Total_Calls']
    daily['Missed Rate'] = daily['Missed'] / daily['Total_Calls']

    # Clean data for clustering
    features = ['Total_Calls', 'Answered Rate']
    daily_clean = daily.dropna(subset=features).copy()

    # Load model if exists, else train & save
    if os.path.exists('kmeans_model.pkl'):
        kmeans = joblib.load('kmeans_model.pkl')
        daily_clean['Cluster'] = kmeans.predict(daily_clean[features])
    else:
        kmeans = KMeans(n_clusters=3, random_state=42)
        daily_clean['Cluster'] = kmeans.fit_predict(daily_clean[features])
        joblib.dump(kmeans, 'kmeans_model.pkl')

    # Map clusters to engagement levels
    cluster_stats = daily_clean.groupby('Cluster')['Answered Rate'].mean().sort_values(ascending=False).reset_index()
    engagement_labels = ['Highly Engaged', 'Moderately Engaged', 'Low Engaged']
    cluster_to_segment = {row['Cluster']: engagement_labels[i] for i, row in cluster_stats.iterrows()}
    daily_clean['Segment'] = daily_clean['Cluster'].map(cluster_to_segment)

    # Silhouette Score
    sil_score = silhouette_score(daily_clean[features], daily_clean['Cluster'])
    print(f"Silhouette Score: {sil_score:.4f}")

    # Centroid data
    centroids = pd.DataFrame(kmeans.cluster_centers_, columns=features)
    centroids['Cluster'] = centroids.index
    centroids['Segment'] = centroids['Cluster'].map(cluster_to_segment)

    print("\n Cluster Centroids:")
    print(centroids[['Cluster', 'Segment', 'Total_Calls', 'Answered Rate']].round(2).to_string(index=False))

    # Segment Summary
    summary = daily_clean.groupby('Segment').agg(
        total_farmers=('Client Number', 'nunique'),
        total_calls=('Total_Calls', 'sum'),
        answered_rate=('Answered Rate', 'mean'),
        missed_rate=('Missed Rate', 'mean'),
        feedback_count=('Feedback', 'sum')
    ).reset_index()

    summary['avg_calls_per_farmer'] = summary['total_calls'] / summary['total_farmers']
    summary['avg_answered_calls_per_farmer'] = summary['answered_rate'] * summary['avg_calls_per_farmer']
    summary['avg_missed_calls_per_farmer'] = summary['missed_rate'] * summary['avg_calls_per_farmer']

    # Hover text
    summary['hover'] = (
        "Segment: " + summary['Segment'] + "<br>" +
        "Total Farmers: " + summary['total_farmers'].astype(str) + "<br>" +
        "Total Calls: " + summary['total_calls'].astype(str) + "<br>" +
        "Answered Rate: " + (summary['answered_rate'] * 100).round(1).astype(str) + "%<br>" +
        "Missed Rate: " + (summary['missed_rate'] * 100).round(1).astype(str) + "%<br>" +
        "Avg Calls per Farmer: " + summary['avg_calls_per_farmer'].round(2).astype(str) + "<br>" +
        "Avg Answered Calls per Farmer: " + summary['avg_answered_calls_per_farmer'].round(2).astype(str) + "<br>" +
        "Avg Missed Calls per Farmer: " + summary['avg_missed_calls_per_farmer'].round(2).astype(str) + "<br>" +
        "Feedback Count: " + summary['feedback_count'].astype(str)
    )

    # Pie Chart
    pie_fig = px.pie(
        summary,
        values='total_farmers',
        names='Segment',
        color='Segment',
        color_discrete_map={
            "Highly Engaged": '#ffc815',
            "Moderately Engaged": '#888888',
            "Low Engaged": '#585858'
        },
        hover_data=['hover'],
        hole=0.4
    )

    pie_fig.update_traces(
        textinfo='label+percent',
        hovertemplate='%{customdata[0]}<extra></extra>'
    )

    pie_fig.update_layout(
        title={
            'text': 'Farmer Segmentation Based on Call Response',
            'font': {
                'family': "'Poppins', sans-serif",
                'size': 16,
                'weight': 'bold'
            }
        },
        template='plotly_white'
    )

    # Show sample farmer details
    print("\n CLUSTER DETAILS PER FARMER:")
    print(
        daily_clean[['Client Number', 'Total_Calls', 'Answered', 'Missed', 'Feedback',
                     'Answered Rate', 'Missed Rate', 'Cluster', 'Segment']]
        .sort_values(by='Segment')
        .head(10)
        .to_string(index=False)
    )

    return pie_fig

def get_top_regions_figure(df, region):
    
    filtered = df[df['Direction'].str.lower() == 'outbound'].copy()
    
    grouped = filtered.groupby(region).agg(
        Farmers=('Client Number', 'nunique'),
        Total_Calls=('Status', 'count'),
        Answered=('Status', lambda x: (x == 'answered').sum()),
        Feedback=('dtmf_input', lambda x: x.notna().sum())
    ).reset_index()

    answered_df = filtered[filtered['Status'].str.lower() == 'answered']
    avg_dur = answered_df.groupby(region)['call_duration'].mean().reset_index(name='Avg_Duration')
    summary = pd.merge(grouped, avg_dur, on=region, how='left').fillna(0)

    # ML scoring
    features = ['Farmers', 'Total_Calls', 'Answered', 'Feedback', 'Avg_Duration']
    X = summary[features]
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    y = X_scaled.sum(axis=1)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_scaled, y)
    predictions = model.predict(X_scaled)

    summary['Score'] = predictions
    summary['Percentage'] = (summary['Score'] / summary['Score'].sum() * 100).round(2)

    r2 = r2_score(y, predictions)
    mae = mean_absolute_error(y, predictions)
    mse = mean_squared_error(y, predictions)

    # Print regression metrics
    print("🔍 Model Accuracy Metrics:")
    print(f"R² Score: {r2:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"Mean Squared Error (MSE): {mse:.4f}")

    # --- Top 5 Regions by Score ---
    top5 = summary.sort_values('Score', ascending=False).head(5).copy()

    label = region.replace('Mapped ', '')
    top5['Hover_Info'] = (
        f"{label}: " + top5[region] + "<br>" +
        "Total Farmers: " + top5['Farmers'].astype(str) + "<br>" +
        "Total Calls: " + top5['Total_Calls'].astype(str) + "<br>" +
        "Answered: " + top5['Answered'].astype(str) + "<br>" +
        "Feedback: " + top5['Feedback'].astype(str) + "<br>" +
        "Avg Duration (sec): " + top5['Avg_Duration'].round(2).astype(str)
    )

    sorted_top5 = top5.sort_values('Percentage')

    fig = px.bar(
        sorted_top5,
        x='Percentage',
        y=region,
        orientation='h',
        text=sorted_top5['Percentage'].astype(str) + '%',
        custom_data=sorted_top5[['Hover_Info']],
        color='Percentage',
        color_continuous_scale=[
            [0.0, "#a0a0a0"], [0.25, "#888888"], [0.5, "#6e6e6e"],
            [0.75, "#585858"], [1.0, "#ffc815"]
        ]
    )

    fig.update_traces(
        textposition='inside',
        hovertemplate="%{customdata[0]}<extra></extra>"
    )

    title_text = f"Top 5 {label}s by Call Response Performance"

    fig.update_layout(
        title={
            'text': title_text,
            'x': 0.5,
            'xanchor': 'center',
            'font': {
                'size': 18,
                'family': 'Poppins, sans-serif'
            }
        },
        xaxis_title='Performance (%)',
        yaxis_title=label,
        coloraxis_showscale=False,
        template='plotly_white'
    )

    return fig, title_text  


def generate_campaign_sunburst(df):
    
    df_clean = df.dropna(subset=['Mapped State', 'Mapped District', 'Mapped Taluk'])
    df_clean = df_clean[df_clean['Direction'].str.lower() == 'outbound'].copy()
    taluk_summary = df_clean.groupby(['Mapped State', 'Mapped District', 'Mapped Taluk']).agg(
    Total_Calls=('Status', 'count'),
    Total_Answered=('Status', lambda x: (x == 'answered').sum()),
    Total_Missed=('Status', lambda x: (x == 'missed').sum()),
    Total_Farmers=('Client Number', 'nunique'),
    Avg_Duration_Answered=('Inbound Duration', lambda x: x[df_clean.loc[x.index, 'Status'].str.lower() == 'answered'].dropna().mean()),
    Avg_Duration_Missed=('Call Duration', lambda x: x[df_clean.loc[x.index, 'Status'].str.lower() == 'missed'].dropna().mean())
).reset_index()

    taluk_summary['Parent'] = taluk_summary['Mapped District']
    taluk_summary['Label'] = taluk_summary['Mapped Taluk']

    # Aggregate at District level
    district_summary = taluk_summary.groupby(['Mapped State', 'Mapped District']).agg(
        Total_Calls=('Total_Calls', 'sum'),
        Total_Answered=('Total_Answered', 'sum'),
        Total_Missed=('Total_Missed', 'sum'),
        Total_Farmers=('Total_Farmers', 'sum'), 
        Avg_Duration_Answered=('Avg_Duration_Answered', 'mean'),
        Avg_Duration_Missed=('Avg_Duration_Missed', 'mean')
    ).reset_index()

    district_summary['Parent'] = district_summary['Mapped State']
    district_summary['Label'] = district_summary['Mapped District']

    # Aggregate at State level
    state_summary = district_summary.groupby('Mapped State').agg(
        Total_Calls=('Total_Calls', 'sum'),
        Total_Answered=('Total_Answered', 'sum'),
        Total_Missed=('Total_Missed', 'sum'),
        Total_Farmers=('Total_Farmers', 'sum'),
        Avg_Duration_Answered=('Avg_Duration_Answered', 'mean'),
        Avg_Duration_Missed=('Avg_Duration_Missed', 'mean')
    ).reset_index()

    state_summary['Parent'] = ""
    state_summary['Label'] = state_summary['Mapped State']

    # Combine all levels
    combined = pd.concat([state_summary, district_summary, taluk_summary], ignore_index=True, sort=False)
    def get_level(row):
            if row['Parent'] == "":
                return "State"
            elif row['Parent'] in state_summary['Mapped State'].values:
                return "District"
            else:
                return "Taluk/Block"

    combined['Level'] = combined.apply(get_level, axis=1)

    combined['customdata'] = combined.apply(lambda row: [
    row['Level'],           
    row['Label'],           
    format_indian(row['Total_Calls']),       
    format_indian(row['Total_Answered']),    
    format_indian(row['Total_Missed']),      
    format_indian(row['Total_Farmers']),     
    f"{row['Avg_Duration_Answered']:.1f}" if pd.notna(row['Avg_Duration_Answered']) else "0.0", 
    f"{row['Avg_Duration_Missed']:.1f}" if pd.notna(row['Avg_Duration_Missed']) else "0.0",    
], axis=1)

    hovertemplate = (
    "<b>%{customdata[0]}: %{customdata[1]}</b><br><br>" +
    "<b>Total Calls:</b> <b>%{customdata[2]}</b><br>" +
    "<b>Answered Calls:</b> <b>%{customdata[3]}</b><br>" +
    "<b>Missed Calls:</b> <b>%{customdata[4]}</b><br>" +
    "<b>Total Farmers:</b> <b>%{customdata[5]}</b><br>" +
    "<b>Avg Answered Duration:</b> <b>%{customdata[6]}s</b><br>" +
    "<b>Avg Missed Duration:</b> <b>%{customdata[7]}s</b><br>" +
    "<extra></extra>"
)

    color_scale = [
    [0.0,  "#a0a0a0"],
    [0.25,  "#888888"   ],     
    [0.5, "#6e6e6e"],  
    [0.75,"#585858"  ],
    [1.0, "#ffc815"]       
]
# Step 1: Set dynamic text color based on top 5% threshold
    threshold = combined['Total_Calls'].quantile(0.95)
    combined['text_color'] = combined['Total_Calls'].apply(lambda x: '#000000' if x >= threshold else '#000000')

# Step 2: Build the sunburst chart
    fig = px.sunburst(
    combined,
    names='Label',
    parents='Parent',
    values='Total_Calls',
    color='Total_Calls',
    color_continuous_scale=color_scale,
    branchvalues='total'
)
# Step 3: Add hover, text template, and custom data
    fig.update_traces(
    customdata=combined['customdata'],
    hovertemplate=hovertemplate,
    texttemplate='%{label}<br>%{percentParent:.1%}',
    insidetextorientation='radial',
    textfont=dict(
        family="'Poppins', sans-serif",
        size=14,
        color=combined['text_color'].tolist()  
    )
)
# Step 4: Fix top-level label (center state name) formatting
    for trace in fig.data:
        trace.texttemplate = [
    f"<b>{label}</b><br><b>{percent:.1%}</b>" if parent != "" else f"<b>{label}</b>"
    for label, parent, percent in zip(trace.labels, trace.parents, trace.values / trace.values.sum())
]
# Step 5: Final layout updates
    fig.update_layout(
    height=450,
    margin=dict(t=40, l=0, r=0, b=0),
    title={
        'text': "Call Analysis by State, District, and Taluk / Block",
        'font': {
            'family': "'Poppins', sans-serif",
            'size': 18,
            'weight': 'bold'
        },
    },
    template='plotly_white'
)

    return fig



stats = get_top_answered_missed_stats(df)

#APP LAYOUT
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    suppress_callback_exceptions=True
)
app.title = "Strive Call Analytics"

app.layout = html.Div([  
            dcc.Store(id='theme-store', data='light'),

            html.Div(
        id='main-theme-container',
            style={
        'backgroundColor': 'white',
        'color': 'black',
        'transition': 'all 0.3s ease-in-out',
        'minHeight': '100vh',
        'padding': '0px'
    },
        children=[   
        html.Div([
        # Header section with bold title
        html.H1("Strive Call Analytics Dashboard", 
        id='dashboard-header',
        style={
            'textAlign': 'center', 
            'marginBottom': '20px', 
            'fontFamily': "'Poppins', sans-serif",
            'fontWeight': 'bold', 
            'fontSize': '20px',
            'color': '#333'  
        }),
        
 html.Div([
    html.Div([
    # Left section: Date range and call direction filter
    html.Div([
            html.Label("Select Date Range:", style={
    'marginRight': '8px',
    'fontWeight': 'bold',
    'fontSize': '14px',
    'color': 'white',  # Gold for emphasis
    'fontFamily': "'Poppins', sans-serif",
    'textShadow': '1px 1px 2px rgba(0,0,0,0.4)',  # Adds subtle shadow for depth
    'letterSpacing': '0.5px'
}),
        dcc.DatePickerRange(
            id='date-range-picker',
            min_date_allowed=df['date'].min().date(),
            max_date_allowed=df['date'].max().date(),
            start_date=None,
            end_date=None,
            display_format='DD/MM/YYYY',
            style={
                'fontSize': '13px',
                'fontFamily': "'Poppins',sans-serif",
            }
        ),

        html.Button("Clear", id='clear-date-range-btn', n_clicks=0, style={
            'padding': '6px 10px',
'marginLeft': '8px',
'fontSize': '13px',
'borderRadius': '6px',
'background': '#ffc815',  
'border': 'none',
'cursor': 'pointer',
'color': '#222',  
'fontWeight': '600',
'fontFamily': "'Poppins', sans-serif",
'boxShadow': '0 3px 6px rgba(0, 0, 0, 0.25)',
'transition': 'all 0.3s ease-in-out',
        }),

        html.Div(style={'width': '30px'}), 

    ], style={
        'display': 'flex',
        'alignItems': 'center',
        'flexWrap': 'wrap',
        'color': 'black'
    }),

    # Right section: Buttons
    html.Div([
        html.Button("Change Theme", id='theme-toggle-btn', n_clicks=0, style={
                
                'padding': '8px 16px',
'marginLeft': '10px',
'borderRadius': '8px',
'cursor': 'pointer',
'background': '#ffc815',  
'color': '#222',
'border': 'none',
'fontWeight': '600',
'fontSize': '14px',
'fontFamily': "'Poppins', sans-serif",
'boxShadow': '0 4px 6px rgba(0, 0, 0, 0.3)',
'transition': 'all 0.3s ease-in-out',
':hover': {
    'transform': 'scale(1.05)',
    'boxShadow': '0 6px 10px rgba(0, 0, 0, 0.4)'


} }),


        html.Button("Show Description", id='toggle-desc-btn', n_clicks=0, style={
            'padding': '8px 16px',
'marginLeft': '10px',
'borderRadius': '8px',
'cursor': 'pointer',
'background': '#ffc815',  # Golden-orange gradient
'color': '#222',
'border': 'none',
'fontWeight': '600',
'fontSize': '14px',
'fontFamily': "'Poppins', sans-serif",
'boxShadow': '0 4px 6px rgba(0, 0, 0, 0.3)',
'transition': 'all 0.3s ease-in-out',
':hover': {
    'transform': 'scale(1.05)',
    'boxShadow': '0 6px 10px rgba(0, 0, 0, 0.4)'}
        }),
    ], style={
        'display': 'flex',
        'alignItems': 'center',
        'flexWrap': 'wrap'
    }),
], style={
    'display': 'flex',
    'justifyContent': 'space-between',
    'alignItems': 'center',
    'width': '100%',
    'padding': '10px 0',
    'backgroundColor': '#585858'
}),
], style={
    'width': '100%',
    'backgroundColor': '#585858',
    'padding': '4px 8px',                 
    'marginBottom': '4px',              
    'boxShadow': '0 1px 4px rgba(0,0,0,0.08)',  
    'borderRadius': '6px',             
    'width': '100%'
}),

html.Div(
    id='filter-container',
    children=[
        dbc.Row([
            dbc.Col([
                html.Label("Select Campaign:", style={
                    'fontWeight': 'bold',
                    'fontSize': '16px',
                    'fontFamily': "'Poppins', sans-serif",
                    'color': 'black',
                    'marginBottom': '5px'
                }),
                html.Div(
                    dcc.Dropdown(
                        id='campaign-dropdown',
                        options=[{'label': 'All', 'value': 'All'}] +
                        [{'label': c, 'value': c} for c in sorted(df['Campaign Name'].dropna().unique()) if str(c).strip().lower() not in ['', 'nan']],
                        placeholder="Select a Campaign",
                        style={
                            'fontSize': '14px',
                            'fontFamily': "'Poppins', sans-serif",
                            'fontWeight': 'bold',
                            'height': '38px',
                            'color': 'black',
                            'border': 'none',
                            'outline': 'none',
                            'boxShadow': 'none',
                            'borderRadius': '12px',
                        }
                    ),
                    style={
                        'border': '2px solid #ffc815',
                        'borderRadius': '12px',
                        'padding': '2px 6px',
                        'boxShadow': 'inset 0 1px 3px rgba(0,0,0,0.1)',
                        'backgroundColor': 'white',
                    }
                )
            ], width=2),

            dbc.Col([
                html.Label("Select State:", style={
                    'fontWeight': 'bold',
                    'fontSize': '16px',
                    'fontFamily': "'Poppins', sans-serif",
                    'color': 'black',
                    'marginBottom': '5px'
                }),
                html.Div(
                    dcc.Dropdown(
                        id='state-dropdown',
                        options=[{'label': 'All', 'value': 'All'}] +
                                [{'label': s, 'value': s} for s in sorted(df['Mapped State'].dropna().unique())],
                        placeholder="Select a State",
                        style={
                            'fontSize': '14px',
                            'fontFamily': "'Poppins', sans-serif",
                            'fontWeight': 'bold',
                            'height': '38px',
                            'color': 'black',
                            'border': 'none',
                            'outline': 'none',
                            'boxShadow': 'none',
                            'borderRadius': '12px',
                        }
                    ),
                    style={
                        'border': '2px solid #ffc815',
                        'borderRadius': '12px',
                        'padding': '2px 6px',
                        'boxShadow': 'inset 0 1px 3px rgba(0,0,0,0.1)',
                        'backgroundColor': 'white',
                    }
                )
            ], width=2),

            # District dropdown
            dbc.Col(
                html.Div(id='district-col', children=[
                    html.Label("Select District:", style={
                        'fontWeight': 'bold',
                        'fontSize': '16px',
                        'fontFamily': "'Poppins', sans-serif",
                        'color': 'black',
                        'marginBottom': '5px'
                    }),
                    html.Div(
                        dcc.Dropdown(
                            id='district-dropdown',
                            options=[{'label': 'All', 'value': 'All'}] +
                                    [{'label': d, 'value': d} for d in sorted(df['Mapped District'].dropna().unique())],
                            placeholder="Select a District",
                            style={
                                'fontSize': '14px',
                                'fontFamily': "'Poppins', sans-serif",
                                'fontWeight': 'bold',
                                'height': '38px',
                                'color': 'black',
                                'border': 'none',
                                'outline': 'none',
                                'boxShadow': 'none',
                                'borderRadius': '12px',
                            }
                        ),
                        style={
                            'border': '2px solid #ffc815',
                            'borderRadius': '12px',
                            'padding': '2px 6px',
                            'boxShadow': 'inset 0 1px 3px rgba(0,0,0,0.1)',
                            'backgroundColor': 'white',
                        }
                    )
                ]),
                width=2
            ),

            # Block dropdown
            dbc.Col(
                html.Div(id='block-col', children=[
                    html.Label("Select Block:", style={
                        'fontWeight': 'bold',
                        'fontSize': '16px',
                        'fontFamily': "'Poppins', sans-serif",
                        'color': 'black',
                        'marginBottom': '5px'
                    }),
                    html.Div(
                        dcc.Dropdown(
                            id='taluk-dropdown',
                            options=[{'label': 'All', 'value': 'All'}] +
                                    [{'label': t, 'value': t} for t in sorted(df['Mapped Taluk'].dropna().unique())],
                            placeholder="Select a Block",
                            style={
                                'fontSize': '14px',
                                'fontFamily': "'Poppins', sans-serif",
                                'fontWeight': 'bold',
                                'height': '38px',
                                'color': 'black',
                                'border': 'none',
                                'outline': 'none',
                                'boxShadow': 'none',
                                'borderRadius': '12px',
                            }
                        ),
                        style={
                            'border': '2px solid #ffc815',
                            'borderRadius': '12px',
                            'padding': '2px 6px',
                            'boxShadow': 'inset 0 1px 3px rgba(0,0,0,0.1)',
                            'backgroundColor': 'white',
                        }
                    )
                ]),
                width=2
            ),

            # Village dropdown
            dbc.Col(
                html.Div(id='village-col', children=[
                    html.Label("Select Village:", style={
                        'fontWeight': 'bold',
                        'fontSize': '16px',
                        'fontFamily': "'Poppins', sans-serif",
                        'color': 'black',
                        'marginBottom': '5px'
                    }),
                    html.Div(
                        dcc.Dropdown(
                            id='village-dropdown',
                            options=[{'label': 'All', 'value': 'All'}] +
                                    [{'label': v, 'value': v} for v in sorted(df['Mapped Village'].dropna().unique())],
                            placeholder="Select a Village",
                            style={
                                'fontSize': '14px',
                                'fontFamily': "'Poppins', sans-serif",
                                'fontWeight': 'bold',
                                'height': '38px',
                                'color': 'black',
                                'border': 'none',
                                'outline': 'none',
                                'boxShadow': 'none',
                                'borderRadius': '12px',
                            }
                        ),
                        style={
                            'border': '2px solid #ffc815',
                            'borderRadius': '12px',
                            'padding': '2px 6px',
                            'boxShadow': 'inset 0 1px 3px rgba(0,0,0,0.1)',
                            'backgroundColor': 'white',
                        }
                    )
                ]),
                width=2
            ),

            dbc.Col([
                html.Label(" ", style={'visibility': 'hidden'}),
                html.Button(
                    'Clear All',
                    id='clear-filters-btn',
                    n_clicks=0,
                    style={
                       'background': '#ffc815',
                       'color': '#222',
                       'border': 'none',
                       'padding': '4px 10px',
                       'borderRadius': '20px',
                       'cursor': 'pointer',
                       'fontWeight': 'bold',
                       'fontSize': '13px',
                       'fontFamily': "'Poppins', sans-serif",
                       'height': '38px',
                       'width': 'auto',
                       'transition': 'transform 0.2s ease, box-shadow 0.3s ease',
                       'display': 'block',
                       'margin': 'auto',
                       'boxShadow': '0 4px 8px rgba(0, 0, 0, 0.2)',
                    }
                )
            ], width=2, style={
                'display': 'flex',
                'alignItems': 'center',
                'justifyContent': 'center'
            }),
        ])
    ],
    style={
        'backgroundColor': 'white',
        'padding': '6px 12px',
        'color': 'black',
        'marginBottom': '6px',
        'boxShadow': '0 1px 4px rgba(0,0,0,0.08)',
        'borderRadius': '8px',
        'width': '100%'
    }
),
html.Div(id='session-summary-box', style={'marginTop': '10px'}) , 
    dcc.Loading(
    id="loading-stat-cards",
    type="default",
    children=dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.H6("Highest Calls Answered Date", className="text-center fw-bold", 
                        style={'fontFamily': "'Poppins', sans-serif", 'color': 'white'}),
                html.P(f"{stats['top_date_answered'].strftime('%d-%m-%Y')} ({stats['top_date_answered'].strftime('%A')})",
                       className="text-center", style={'fontSize': '20px', 'fontFamily': "'Poppins', sans-serif", 'color': 'white'}),
                html.H2(f"{stats['top_date_answered_count']:,}",
                        className="text-center fw-bold", style={'color': 'white', 'fontSize': '28px', 'fontFamily': "'Poppins', sans-serif"})
            ])
        ], className='shadow-sm border-0', style={'height': '150px', 'backgroundColor': '#585858'}), width=3),

        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.H6("Highest Calls Missed Date", className="text-center fw-bold", 
                        style={'fontFamily': "'Poppins', sans-serif", 'color': 'black'}),
                html.P(f"{stats['top_date_missed'].strftime('%d-%m-%Y')} ({stats['top_date_missed'].strftime('%A')})",
                       className="text-center", style={'fontSize': '20px', 'fontFamily': "'Poppins', sans-serif", 'color': 'black'}),
                html.H2(f"{stats['top_date_missed_count']:,}",
                        className="text-center fw-bold", style={'color': 'black', 'fontSize': '28px', 'fontFamily': "'Poppins', sans-serif"})
            ])
        ], className='shadow-sm border-0', style={'height': '150px', 'backgroundColor': '#ffc815'}), width=3),

        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.H6("Top Answered Calls Hour", className="text-center fw-bold", 
                        style={'fontFamily': "'Poppins', sans-serif", 'color': 'white'}),
                html.P(f"{(stats['top_hour_answered'] % 12 or 12)}:00 {'AM' if stats['top_hour_answered'] < 12 else 'PM'}",
                       className="text-center", style={'fontSize': '20px', 'fontFamily': "'Poppins', sans-serif", 'color': 'white'}),
                html.H2(f"{stats['top_hour_answered_count']:,}",
                        className="text-center fw-bold", style={'color': 'white', 'fontSize': '28px', 'fontFamily': "'Poppins', sans-serif"})
            ])
        ], className='shadow-sm border-0', style={'height': '150px', 'backgroundColor': '#585858'}), width=3),

        dbc.Col(dbc.Card([
            dbc.CardBody([
                html.H6("Top Missed Calls Hour", className="text-center fw-bold", 
                        style={'fontFamily': "'Poppins', sans-serif", 'color': 'black'}),
                html.P(f"{(stats['top_hour_missed'] % 12 or 12)}:00 {'AM' if stats['top_hour_missed'] < 12 else 'PM'}",
                       className="text-center", style={'fontSize': '20px', 'fontFamily': "'Poppins', sans-serif", 'color': 'black'}),
                html.H2(f"{stats['top_hour_missed_count']:,}",
                        className="text-center fw-bold", style={'color': 'black', 'fontSize': '28px', 'fontFamily': "'Poppins', sans-serif"})
            ])
        ], className='shadow-sm border-0', style={'height': '150px', 'backgroundColor': '#ffc815'}), width=3),
    ], className="gy-3")
),

# First Row
dbc.Row([
    dbc.Col(
        dcc.Loading(
            id="loading-cluster-fig",
            type="circle",
            children=dcc.Graph(id='cluster-fig', style={'height': '370px', 'width': '100%'})
        ),
        width=4,
        style={'padding': '5px'}
    ),
    dbc.Col(
        dcc.Loading(
            id="loading-call-duration",
            type="circle",
            children=dcc.Graph(id='call-duration-fig', style={'height': '370px', 'width': '100%'})
        ),
        width=4,
        style={'padding': '5px'}
    ),
    dbc.Col(
        dcc.Loading(
            id="loading-ring-duration",
            type="circle",
            children=dcc.Graph(id='ring-duration-fig', style={'height': '370px', 'width': '100%'})
        ),
        width=4,
        style={'padding': '5px'}
    ),
], className="g-0", style={
    'marginTop': '10px',
    'marginLeft': '0',
    'marginRight': '0',
    'width': '100%',
    'boxSizing': 'border-box'
}),

# Second Row
dbc.Row([
    dbc.Col(
        dcc.Loading(
            id="loading-feedback-failed",
            type="circle",
            children=dcc.Graph(id='feedback-failed-fig', style={'height': '370px', 'width': '100%'})
        ),
        width=4,
        style={'padding': '5px'}
    ),
    dbc.Col(
        dcc.Loading(
            id="loading-inbound-triggered",
            type="circle",
            children=dcc.Graph(id='inbound-triggered-fig', style={'height': '370px', 'width': '100%'})
        ),
        width=4,
        style={'padding': '5px'}
    ),
    dbc.Col(
        dcc.Loading(
            id="loading-pie-fig",
            type="circle",
            children=dcc.Graph(id='pie-fig', style={'height': '370px', 'width': '100%'})
        ),
        width=4,
        style={'padding': '5px'}
    ),
], className="g-1", style={
    'marginTop': '10px',
    'marginLeft': '0px',
    'marginRight': '0px',
    'boxSizing': 'border-box'
}),


dbc.Row([
    dbc.Col([
    dcc.Loading(
        id="funnel-loading",
        type="circle",  
        children=[
            dcc.Graph(id='funnel-graph', figure=create_funnel_chart(df))
        ]
    )
], width=6, style={
    'padding': '10px',
    'display': 'flex',
    'alignItems': 'center',
    'justifyContent': 'center'
}),


dbc.Col([
    html.Div([
        dcc.Tabs(
    id='region-type-tabs',
    value='Village',
    parent_className='custom-tabs',
    className='custom-tabs-container',
    style={'border': 'none'},
    children=[
        dcc.Tab(label='District', value='District', style={
            'backgroundColor': '#888888',
            'color': 'white',
            'padding': '4px 10px',
            'fontWeight': '600',
            'fontSize': '14px',
            'borderRadius': '8px 8px 0 0',
            'marginRight': '4px',
            'border': 'none',
            'outline': 'none',
            'boxShadow': 'none',
            'transition': 'all 0.3s ease'  # 👈 added transition
        }, selected_style={
            'backgroundColor': '#a0a0a0',
            'color': 'white',
            'border': 'none',
            'borderRadius': '8px 8px 0 0',
            'fontWeight': '600',
            'fontSize': '14px',
            'padding': '4px 10px',
            'outline': 'none',
            'boxShadow': 'inset 0px -2px 6px rgba(0,0,0,0.2)',
            'transition': 'all 0.3s ease'  # 👈 added transition
        }),
        dcc.Tab(label='Block', value='Block', style={
            'backgroundColor': '#585858',
            'color': 'white',
            'padding': '4px 10px',
            'fontWeight': '600',
            'fontSize': '14px',
            'borderRadius': '8px 8px 0 0',
            'marginRight': '4px',
            'border': 'none',
            'outline': 'none',
            'boxShadow': 'none',
            'transition': 'all 0.3s ease'
        }, selected_style={
            'backgroundColor': '#707070',
            'color': 'white',
            'border': 'none',
            'borderRadius': '8px 8px 0 0',
            'fontWeight': '600',
            'fontSize': '14px',
            'padding': '4px 10px',
            'outline': 'none',
            'boxShadow': 'inset 0px -2px 6px rgba(0,0,0,0.2)',
            'transition': 'all 0.3s ease'
        }),
        dcc.Tab(label='Village', value='Village', style={
            'backgroundColor': '#ffc815',
            'color': '#222',
            'padding': '4px 10px',
            'fontWeight': '600',
            'fontSize': '14px',
            'borderRadius': '8px 8px 0 0',
            'border': 'none',
            'outline': 'none',
            'boxShadow': 'none',
            'transition': 'all 0.3s ease'
        }, selected_style={
            'backgroundColor': '#ffda3b',
            'color': '#222',
            'border': 'none',
            'borderRadius': '8px 8px 0 0',
            'fontWeight': '600',
            'fontSize': '14px',
            'padding': '4px 10px',
            'outline': 'none',
            'boxShadow': 'inset 0px -2px 6px rgba(0,0,0,0.2)',
            'transition': 'all 0.3s ease'
        })
    ]
),

        dcc.Loading(
            type='circle',
            children=dcc.Graph(id='top-5-region-graph', config={'displayModeBar': False}, style={'marginTop': '10px'})
        )
    ])
], width=6, style={
    'padding': '5px',
    'display': 'flex',
    'flexDirection': 'column',
    'justifyContent': 'flex-start',
    'minHeight': '100%'
}),

   

html.Div([
    dcc.Loading(
        id='loading-sunburst',
        type='circle',
        children=dcc.Graph(id='sunburst-chart')
    )
], style={'width': '50%', 'padding': '0', 'boxSizing': 'border-box'}),


dcc.Loading(
    id='loading-prediction-graph',
    type='circle', 
    children=[ 
            dcc.Graph(
            id='prediction-line-graph',
)]
),

], style={'padding': '20px', 'backgroundColor': '#f8f9fa'})
        
])
])
])

@app.callback(
    Output('filter-container', 'style'),
    Input('campaign-dropdown', 'value'),
    prevent_initial_call=True
)
def update_background(campaign_value):
    """
    Change background color if any campaign other than 'All' is selected,
    else use default color for 'All' or no selection.
    """
    default_color = 'white'  
    if campaign_value == 'All' or not campaign_value:
        color = default_color
    else:
        color = '#FEFBEA'  

    return {
        'backgroundColor': color,
        'padding': '10px 15px',
        'borderRadius': '10px',
        'boxShadow': '0 2px 6px rgba(0,0,0,0.1)'
    }

@app.callback(
    Output('campaign-dropdown', 'value'),
    Output('campaign-dropdown', 'options'),
    Output('state-dropdown', 'value'),
    Output('state-dropdown', 'options'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('clear-filters-btn', 'n_clicks'),
    prevent_initial_call=True
)

def sync_campaign_and_state(campaign_value, state_value, clear_clicks):
    triggered = dash.callback_context.triggered_id

    all_states = sorted(df['Mapped State'].dropna().unique())
    all_campaigns = sorted(df['Campaign Name'].dropna().unique())
    campaign_options = [{'label': 'All', 'value': 'All'}] + [
    {'label': c, 'value': c} for c in all_campaigns if str(c).strip().lower() not in ['', 'nan']
]
    state_options = [{'label': 'All', 'value': 'All'}] + [{'label': s, 'value': s} for s in all_states]
    # Case 1: Clear button clicked
    if triggered == 'clear-filters-btn':
        return None, campaign_options, None, state_options

    # Case 2: Campaign changed
    elif triggered == 'campaign-dropdown' and campaign_value:
        matching = df[df['Campaign Name'] == campaign_value]
        matched_state = matching['Mapped State'].iloc[0] if not matching.empty else None
        return campaign_value, campaign_options, matched_state, [{'label': matched_state, 'value': matched_state}] if matched_state else state_options

    # Case 3: State changed
    elif triggered == 'state-dropdown' and state_value:
        matching = df[df['Mapped State'] == state_value]
        campaigns_in_state = sorted(matching['Campaign Name'].dropna().unique())
        filtered_campaign_options = [{'label': c, 'value': c} for c in campaigns_in_state]
        matched_campaign = campaigns_in_state[0] if len(campaigns_in_state) == 1 else None
        return matched_campaign, filtered_campaign_options, state_value, state_options

    return None, campaign_options, None, state_options


@app.callback(
    Output('main-theme-container', 'style'),
    Output('theme-store', 'data'),
    Input('theme-toggle-btn', 'n_clicks'),
    State('theme-store', 'data'),
    prevent_initial_call=True 
)
def toggle_theme(n_clicks, current_theme):
    new_theme = 'dark' if current_theme == 'light' else 'light'

    style = {
        'backgroundColor': '#1E1E2F' if new_theme == 'dark' else 'white',
        'color': 'white' if new_theme == 'dark' else 'black',
        'transition': 'all 0.3s ease-in-out',
        'minHeight': '100vh',
        'padding': '10px'
    }

    return style, new_theme


@app.callback(
    Output('district-dropdown', 'options'),
    Input('state-dropdown', 'value'),
    prevent_initial_call=True
)
def update_district_options(state):
    if state == 'All' or not state:
        return [{'label': 'All', 'value': 'All'}] + [{'label': d, 'value': d} for d in sorted(df['Mapped District'].dropna().unique())]
    dff = df[df['Mapped State'] == state]
    return [{'label': 'All', 'value': 'All'}] + [{'label': d, 'value': d} for d in sorted(dff['Mapped District'].dropna().unique())]

@app.callback(
    Output('taluk-dropdown', 'options'),
    Input('district-dropdown', 'value'),
    State('state-dropdown', 'value')
)
def update_taluk_options(district, state):
    if district == 'All' or not district:
        return [{'label': 'All', 'value': 'All'}] + [{'label': t, 'value': t} for t in sorted(df['Mapped Taluk'].dropna().unique())]
    dff = df[(df['Mapped District'] == district) & (df['Mapped State'] == state)]
    return [{'label': 'All', 'value': 'All'}] + [{'label': t, 'value': t} for t in sorted(dff['Mapped Taluk'].dropna().unique())]

@app.callback(
    Output('village-dropdown', 'options'),
    Input('taluk-dropdown', 'value'),
    State('district-dropdown', 'value'),
    State('state-dropdown', 'value')
)
def update_village_options(taluk, district, state):
    if taluk == 'All' or not taluk:
        return [{'label': 'All', 'value': 'All'}] + [{'label': v, 'value': v} for v in sorted(df['Mapped Village'].dropna().unique())]
    dff = df[(df['Mapped Taluk'] == taluk) & (df['Mapped District'] == district) & (df['Mapped State'] == state)]
    return [{'label': 'All', 'value': 'All'}] + [{'label': v, 'value': v} for v in sorted(dff['Mapped Village'].dropna().unique())]



@app.callback(
    [
        Output('campaign-dropdown', 'value', allow_duplicate=True),
        Output('state-dropdown', 'value', allow_duplicate=True),
        Output('district-dropdown', 'value', allow_duplicate=True),
        Output('taluk-dropdown', 'value', allow_duplicate=True),
        Output('village-dropdown', 'value', allow_duplicate=True),
    ],
    Input('clear-filters-btn', 'n_clicks'),
    prevent_initial_call=True 
)


def clear_all_dropdowns(n_clicks):
    if n_clicks > 0:
        return [None, None, None, None, None]  
    return dash.no_update


@app.callback(
    Output('date-range-picker', 'start_date'),
    Output('date-range-picker', 'end_date'),
    Input('clear-date-range-btn', 'n_clicks'),
    prevent_initial_call=True
)
def clear_date_range(n):
    return None, None


################  CALLBACKS FOR THE DATE RANGE , REGIONS ###############

#CALL BACK TOP 5 REGIONS 
@app.callback(
    Output('top-5-region-graph', 'figure'),
    Input('region-type-tabs', 'value'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value'),
    Input('theme-store', 'data')
)
def update_top_region_figure(region_type, start_date, end_date,
                              campaign, state, district, block, village, theme):

    region_map = {
        'District': 'Mapped District',
        'Block': 'Mapped Taluk',
        'Village': 'Mapped Village'
    }
    selected_region = region_map.get(region_type, 'Mapped Village')

    filtered_df = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    
    fig, _ = get_top_regions_figure(filtered_df, selected_region)
    return fig

# CALL BACKS OF THE CALL DURATION
@app.callback(
    Output('call-duration-fig', 'figure'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value')
)
def update_call_duration_fig(start_date, end_date,campaign,state, district, block, village):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return generate_call_duration_fig(dff)

# CALL BACK FOR THE RING DURATION

@app.callback(
    Output('ring-duration-fig', 'figure'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value')
)
def update_ring_duration_fig(start_date, end_date,campaign, state, district, block, village):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return generate_ring_duration_fig(dff)

# CALL BACKS FOR THE ALL ANSWERED VS ALL MISSED 
@app.callback(
    Output('cluster-fig', 'figure'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value')
)
def update_cluster_fig(start_date, end_date,campaign,state, district, block, village):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return generate_farmer_cluster_pie(dff)

# CALL BACKS FOR THE FAILED OUTBOUND AND THE FAILED FEEDBACK

@app.callback(
    Output('feedback-failed-fig', 'figure'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value')
)
def update_failed_feedback_fig(start_date, end_date, campaign,state, district, block, village):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return generate_failed_feedback_outbound_fig(dff)

# CALL BACKS FOR THE INBOUND TRIGGER 

@app.callback(
    Output('inbound-triggered-fig', 'figure'),  
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value')
)
def update_inbound_trigger_fig(start_date, end_date,campaign, state, district, block, village):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return generate_inbound_trigger_fig(dff)

# CALL BACK FOR THE FUNNEL GRAPH 
@app.callback(
    Output('funnel-graph', 'figure'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value')
)
def update_funnel_chart_fig(start_date, end_date,campaign, state, district, block, village):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return create_funnel_chart(dff)

# CALL BACK FOR THE SEGEMENTATION OF THE FARMERS 

@app.callback(
    Output('pie-fig', 'figure'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value')
)
def update_segement_farmers_fig(start_date, end_date, campaign,state, district, block, village):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return segment_farmers_by_call_response(dff)

#CALL BACK FOR THE SUNBURST GRAPH  
@app.callback(
    Output('sunburst-chart', 'figure'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value')
)
def update_sunburst_graph_fig(start_date, end_date, campaign, state, district, block, village):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return generate_campaign_sunburst(dff)

@app.callback(
    Output('prediction-line-graph', 'figure'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value')
)
def update_prediction_graph_fig(start_date, end_date, campaign, state, district, block, village):
    if not start_date or not end_date:
        return go.Figure()  # No date selected
    
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    
    return generate_forecast_summary(dff)


if __name__ == '__main__':
    app.run(debug=True)

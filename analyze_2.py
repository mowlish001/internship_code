from pymongo import MongoClient
import dash
from dash import ctx  
from dash import dcc, html, Input, Output,State
import dash_bootstrap_components as dbc
import plotly.express as px
import pandas as pd
import numpy as np
from dash import Dash, html, dcc, Output, Input
from plotly.subplots import make_subplots
import plotly.graph_objects as go
from datetime import timedelta
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.tree import DecisionTreeClassifier
import warnings
import os
import joblib

warnings.filterwarnings("ignore")
os.environ["LOKY_MAX_CPU_COUNT"] = "4"  

client = MongoClient("mongodb://localhost:27017/")
db = client['IVR_DATABASE_FRESH']
collection = db['may_month_data']
data_from_mongo = list(collection.find())
df = pd.DataFrame(data_from_mongo)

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

def generate_inbound_trigger_fig(df, theme='light'):
    plotly_theme = 'plotly_dark' if theme == 'dark' else 'plotly_white'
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
        return go.Figure()

    model = CatBoostClassifier(iterations=100, learning_rate=0.1, depth=3, scale_pos_weight=5, verbose=0, random_state=42)
    model.fit(X, y)

    df['trigger_prob'] = model.predict_proba(features.fillna(0))[:, 1]

    missed_mask = df['prev_missed'] == 1
    answered_mask = df['prev_answered'] == 1
    feedback_mask = df['prev_feedback'] == 1

    missed_avg = df[missed_mask]['trigger_prob'].mean() * 100
    answered_avg = df[answered_mask]['trigger_prob'].mean() * 100
    feedback_avg = df[feedback_mask]['trigger_prob'].mean() * 100

    missed_count = df[missed_mask & (df['is_triggered'] == 1)].shape[0]
    answered_count = df[answered_mask & (df['is_triggered'] == 1)].shape[0]
    feedback_count = df[feedback_mask & (df['is_triggered'] == 1)].shape[0]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=["After Missed"],
        y=[missed_avg],
        marker_color="#ffc815",
        name="Missed",
        text=[f"{missed_avg:.1f}%"],
        textposition='auto',
        customdata=[[missed_count]],
        hovertemplate="<b>%{x}</b><br>Predicted Likelihood: %{y:.2f}%<br>Total Inbound Calls: %{customdata[0]}<extra></extra>"
    ))

    fig.add_trace(go.Bar(
        x=["After Answered"],
        y=[answered_avg],
        marker_color="#888888",
        name="Answered",
        text=[f"{answered_avg:.1f}%"],
        textposition='auto',
        customdata=[[answered_count]],
        hovertemplate="<b>%{x}</b><br>Predicted Likelihood: %{y:.2f}%<br>Total Inbound Calls: %{customdata[0]}<extra></extra>"
    ))

    fig.add_trace(go.Bar(
        x=["After Feedback"],
        y=[feedback_avg],
        marker_color="#585858",
        name="Feedback",
        text=[f"{feedback_avg:.1f}%"],
        textposition='auto',
        customdata=[[feedback_count]],
        hovertemplate="<b>%{x}</b><br>Predicted Likelihood: %{y:.2f}%<br>Total Inbound Calls: %{customdata[0]}<extra></extra>"
    ))

    fig.update_layout(
    title={
        'text': "Inbound Calls After Outbound Calls",
        'font': {'family': "'Poppins', sans-serif", 'size': 16, 'weight': 'bold'},
        'x': 0.5,
        'xanchor': 'center'
    },
    barmode='group',
    margin=dict(t=50, l=40, r=40, b=50),
    xaxis_title="Trigger Type",
    yaxis_title="Inbound Call Probability (%)",
    template=plotly_theme,
    legend=dict(
        title="Outbound Call Type",
        orientation="h",
        y=1.05,
        x=0.5,     
        xanchor="center",
        font=dict(size=12)
    )
)
    return fig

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


def generate_forecast_summary(df,theme ='light',eval_days=3, forecast_days=3, model_dir='models'):
    
    os.makedirs(model_dir, exist_ok=True) 
    
    plotly_theme = 'plotly_dark' if theme == 'dark' else 'plotly_white'
    
    start_date = df['date'].min()
    end_date = df['date'].max()

    df_filtered = df[(df['date'] >= start_date) & (df['date'] <= end_date)].copy()
    df_filtered['Status'] = df_filtered['Status'].str.lower()
    df_filtered['date'] = pd.to_datetime(df_filtered['date'])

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
        template=plotly_theme,
        height=420,
        title={
            'text': 'Outbound Calls Answered and Missed Rate (Actual vs Predicted)',
            'font': {
                'family': "'Poppins', sans-serif",
                'size': 16,
                'weight': 'bold'
            },
            'x': 0.5,
            'xanchor': 'center'
        },
        xaxis_title='Date',
        yaxis_title='Answered Rate (%)',
        legend_title='Data Type'
    )

    return figure


def generate_call_duration_fig(df,theme='light'):
    
    plotly_theme = 'plotly_dark' if theme == 'dark' else 'plotly_white'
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
    title={
        'text': "Call Duration Distribution & Feedback Count",
        'font': {
            'family': "'Poppins', sans-serif",
            'size': 16,
            'weight': 'bold'
        },
        'x': 0.5, 
        'xanchor': 'center'
    },
    template= plotly_theme,
    margin=dict(t=60, b=40, l=40, r=20),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=0.95, 
        xanchor="center",
        x=0.5,
        font=dict(size=12)
    ),
    yaxis=dict(title="Call Count")
)


    return fig


def generate_ring_duration_fig(df,theme ='light'):
    
    plotly_theme = 'plotly_dark' if theme == 'dark' else 'plotly_white'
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
    title={
        'text': "Ring Duration Distribution (Missed vs Answered)",
        'font': {
            'family': "'Poppins', sans-serif",
            'size': 16,
            'weight': 'bold'
        },
        'x': 0.5, 
        'xanchor': 'center'
    },
    template=plotly_theme,
    barmode='group',
    margin=dict(t=60, b=40, l=40, r=20),
    yaxis=dict(title="Ring Duration Count"),
    xaxis=dict(
        tickangle=-30)
)


    return fig


def generate_farmer_cluster_bar(df, theme='light'):
    
    
    plotly_theme = 'plotly_dark' if theme == 'dark' else 'plotly_white'
    outbound_df = df[df['Direction'].str.lower() == 'outbound'].copy()
    farmer_df = outbound_df.groupby(['Client Number', 'Mapped State']).agg({
        'Status': lambda x: list(x),
        'DTMF Response': lambda x: list(x)
    }).reset_index()

    def classify_farmer(statuses):
        statuses = [s.lower() for s in statuses if pd.notna(s)]
        if statuses and all(s == 'answered' for s in statuses):
            return 'Answered All Calls'
        elif statuses and all(s == 'missed' for s in statuses):
            return 'Missed All Calls'
        else:
            return None

    farmer_df['Cluster'] = farmer_df['Status'].apply(classify_farmer)
    farmer_df = farmer_df[farmer_df['Cluster'].notna()]

    cluster_counts = farmer_df.groupby(['Mapped State', 'Cluster']).size().unstack(fill_value=0)
    fig = go.Figure()
    colors = {'Answered All Calls': '#ffc815', 'Missed All Calls': '#585858'}

    for cluster in cluster_counts.columns:
        fig.add_trace(go.Bar(
        x=cluster_counts.index,
        y=cluster_counts[cluster],
        name=cluster,
        marker_color=colors.get(cluster, '#888888'),
        customdata=cluster_counts[cluster].values,
        hovertemplate='State: %{x}<br>Farmers: %{customdata}<extra></extra>'
    ))


    fig.update_layout(
        title={
            'text': 'Farmers Answered and Missed All Calls',
            'font': {
                'family': "'Poppins', sans-serif",
                'size': 16,
                'weight': 'bold'
            },
            'x': 0.5,
            'xanchor': 'center'
        },
        xaxis_title='State',
        yaxis_title='Number of Farmers',
        barmode='group',
        margin=dict(t=60, b=40, l=40, r=20),
        template=plotly_theme
    )

    return fig



def create_funnel_chart(df,theme='light'):
    
    plotly_theme = 'plotly_dark' if theme == 'dark' else 'plotly_white'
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
    title={
        'text': "Call Engagement Overview",
        'font': {
            'family': "'Poppins', sans-serif",
            'size': 16,
            'weight': 'bold'
        },
        'x': 0.5,
        'xanchor': 'center'
    },
    margin=dict(t=60, l=40, r=40, b=50),
    template=plotly_theme,
)


    return fig

def generate_failed_feedback_outbound_fig(df,theme='light'):
    
    plotly_theme = 'plotly_dark' if theme == 'dark' else 'plotly_white'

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

    
    merged = pd.merge(
        failed_feedback_by_state,
        failed_outbound_by_state,
        on='Mapped State',
        how='outer'
    ).fillna(0)

    
    colors = ['#585858', '#ffc815']  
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
    title={
        'text': 'State-wise Failed Feedback and Failed Outbound Calls',
        'font': {
            'family': "'Poppins', sans-serif",
            'size': 16,
            'weight': 'bold'
        },
        'x': 0.5,
        'xanchor': 'center'
    },
    xaxis_title='State',
    yaxis_title='Number of Failed Calls',
    template= plotly_theme,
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


def segment_farmers_by_call_response(df,theme ='light'):
    
    plotly_theme = 'plotly_dark' if theme == 'dark' else 'plotly_white'
    outbound_df = df[df['Direction'].str.lower() == 'outbound']
    outbound_df = outbound_df[outbound_df['date'].notna()].copy()

    daily = outbound_df.groupby('Client Number').agg(
        Total_Calls=('call_id', 'count'),
        Answered=('Status', lambda x: (x.str.lower() == 'answered').sum()),
        Missed=('Status', lambda x: (x.str.lower() == 'missed').sum()),
        Feedback=('DTMF Filled', 'sum')
    ).reset_index()


    daily['Answered Rate'] = daily['Answered'] / daily['Total_Calls']
    daily['Missed Rate'] = daily['Missed'] / daily['Total_Calls']

    features = ['Total_Calls', 'Answered Rate']
    daily_clean = daily.dropna(subset=features).copy()
    model_path = 'farmer_segment_kmeans_model.pkl'

    if os.path.exists(model_path):
        kmeans = joblib.load(model_path)
        daily_clean['Cluster'] = kmeans.predict(daily_clean[features])
        print("Loaded saved KMeans model.")
    else:
        kmeans = KMeans(n_clusters=3, random_state=42)
        daily_clean['Cluster'] = kmeans.fit_predict(daily_clean[features])
        joblib.dump(kmeans, model_path)
        print("Trained new KMeans model and saved.")

    cluster_stats = daily_clean.groupby('Cluster')['Answered Rate'].mean().sort_values(ascending=False).reset_index()
    engagement_labels = ['Highly Engaged', 'Moderately Engaged', 'Low Engaged']
    cluster_to_segment = {row['Cluster']: engagement_labels[i] for i, row in cluster_stats.iterrows()}
    daily_clean['Segment'] = daily_clean['Cluster'].map(cluster_to_segment)


    sil_score = silhouette_score(daily_clean[features], daily_clean['Cluster'])
    print(f"Silhouette Score: {sil_score:.4f}")

    centroids = pd.DataFrame(kmeans.cluster_centers_, columns=features)
    centroids['Cluster'] = centroids.index
    centroids['Segment'] = centroids['Cluster'].map(cluster_to_segment)

    print("\n Cluster Centroids:")
    print(centroids[['Cluster', 'Segment', 'Total_Calls', 'Answered Rate']].round(2).to_string(index=False))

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

    summary['hover'] = (
        "Segment: " + summary['Segment'] + "<br>" +
        "Total Farmers: " + summary['total_farmers'].astype(str) + "<br>" +
        "Total Calls: " + summary['total_calls'].astype(str) + "<br>" +
        "Answered Rate: " + (summary['answered_rate'] * 100).round(1).astype(str) + "%<br>" +
        "Missed Rate: " + (summary['missed_rate'] * 100).round(1).astype(str) + "%<br>" +
        "Calls per Farmer: " + summary['avg_calls_per_farmer'].round(2).astype(str) + "<br>" +
        "Avg Answered Calls per Farmer: " + summary['avg_answered_calls_per_farmer'].round(2).astype(str) + "<br>" +
        "Avg Missed Calls per Farmer: " + summary['avg_missed_calls_per_farmer'].round(2).astype(str) + "<br>" +
        "Feedback Count: " + summary['feedback_count'].astype(str)
    )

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
            },
            'x': 0.5,  
            'xanchor': 'center'
        },
        template= plotly_theme
    )

    print("\n CLUSTER DETAILS PER FARMER:")
    print(
        daily_clean[['Client Number', 'Total_Calls', 'Answered', 'Missed', 'Feedback',
                     'Answered Rate', 'Missed Rate', 'Cluster', 'Segment']]
        .sort_values(by='Segment')
        .head(10)
        .to_string(index=False)
    )

    return pie_fig

def get_top_regions_figure(df, region,theme ='light'):
    
    plotly_theme = 'plotly_dark' if theme == 'dark' else 'plotly_white'
    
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

    print("🔍 Model Accuracy Metrics:")
    print(f"R² Score: {r2:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"Mean Squared Error (MSE): {mse:.4f}")

    n = min(5, len(summary))
    top5 = summary.sort_values('Score', ascending=False).head(n).copy()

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
                'size': 16,
                'family': 'Poppins, sans-serif',
                'weight': 'bold'
            }
        },
        xaxis_title='Performance (%)',
        yaxis_title=label,
        coloraxis_showscale=False,
        template=plotly_theme
    )

    return fig, title_text  


def generate_campaign_sunburst(df, theme='light'):

    plotly_theme = 'plotly_dark' if theme == 'dark' else 'plotly_white'

    for col in ['Mapped State', 'Mapped District', 'Mapped Taluk']:
        df[col] = df[col].fillna('').astype(str).str.title().str.strip()
        
    df = df[
        (df['Mapped State'] != '') & (df['Mapped State'].str.lower() != 'unknown') &
        (df['Mapped District'] != '') & (df['Mapped District'].str.lower() != 'unknown') &
        (df['Mapped Taluk'] != '') & (df['Mapped Taluk'].str.lower() != 'unknown')
    ].copy()

    print(" Total Rows After Cleaning Missing Values:", df.shape[0])
    print("Unique Mapped States:", df['Mapped State'].nunique())
    print("Unique Mapped Districts:", df['Mapped District'].nunique())
    print("Unique Mapped Taluks:", df['Mapped Taluk'].nunique())

    # Step 3: Filter Outbound Calls Only
    df_clean = df[df['Direction'].str.lower() == 'outbound'].copy()
    print(" Rows After Outbound Filter:", df_clean.shape[0])   

    taluk_summary = df_clean.groupby(
        ['Mapped State', 'Mapped District', 'Mapped Taluk']
    ).agg(
        Total_Calls=('Status', 'count'),
        Total_Answered=('Status', lambda x: (x == 'answered').sum()),
        Total_Missed=('Status', lambda x: (x == 'missed').sum()),
        Total_Farmers=('Client Number', 'nunique'),
        Avg_Duration_Answered=('Inbound Duration', lambda x: x[df_clean.loc[x.index, 'Status'] == 'answered'].dropna().mean()),
        Avg_Duration_Missed=('Call Duration', lambda x: x[df_clean.loc[x.index, 'Status'] == 'missed'].dropna().mean())
    ).reset_index()

    taluk_summary['Parent'] = taluk_summary['Mapped District']
    taluk_summary['Label'] = taluk_summary['Mapped Taluk']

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

    combined = pd.concat([state_summary, district_summary, taluk_summary], ignore_index=True)

    combined = combined[
        (combined['Label'] != 'Unknown') &
        (combined['Parent'] != 'Unknown')
    ].copy()

    # Level Identifier
    def get_level(row):
        if row['Parent'] == "":
            return "State"
        elif row['Parent'] in state_summary['Mapped State'].values:
            return "District"
        else:
            return "Taluk/Block"

    combined['Level'] = combined.apply(get_level, axis=1)

    # Custom Hover Data
    combined['customdata'] = combined.apply(lambda row: [
        row['Level'],
        row['Label'],
        f"{row['Total_Calls']:,}",
        f"{row['Total_Answered']:,}",
        f"{row['Total_Missed']:,}",
        f"{row['Total_Farmers']:,}",
        f"{row['Avg_Duration_Answered']:.1f}" if pd.notna(row['Avg_Duration_Answered']) else "0.0",
        f"{row['Avg_Duration_Missed']:.1f}" if pd.notna(row['Avg_Duration_Missed']) else "0.0",
    ], axis=1)

    # Hover Template
    hovertemplate = (
        "<b>%{customdata[0]}: %{customdata[1]}</b><br><br>"
        "<b>Total Calls:</b> %{customdata[2]}<br>"
        "<b>Answered Calls:</b> %{customdata[3]}<br>"
        "<b>Missed Calls:</b> %{customdata[4]}<br>"
        "<b>Total Farmers:</b> %{customdata[5]}<br>"
        "<b>Avg Answered Duration:</b> %{customdata[6]}s<br>"
        "<b>Avg Missed Duration:</b> %{customdata[7]}s<br>"
        "<extra></extra>"
    )

    # Build Sunburst Graph
    fig = px.sunburst(
        combined,
        names='Label',
        parents='Parent',
        values='Total_Calls',
        color='Total_Calls',
        color_continuous_scale=[
            [0.0, "#a0a0a0"],
            [0.25, "#888888"],
            [0.5, "#6e6e6e"],
            [0.75, "#585858"],
            [1.0, "#ffc815"]
        ],
        branchvalues='total'
    )

    fig.update_traces(
        customdata=combined['customdata'],
        hovertemplate=hovertemplate,
        texttemplate='%{label}<br>%{percentParent:.1%}',
        insidetextorientation='radial',
        textfont=dict(size=13, color='black' if theme == 'light' else 'white')
    )

    fig.update_layout(
        height=450,
        margin=dict(t=50, l=0, r=0, b=0),
        template=plotly_theme,
        title={
            'text': "Call Analysis by State, District, and Taluk/Block",
            'x': 0.5,
            'xanchor': 'center',
            'font': {'family': "'Poppins', sans-serif", 'size': 16, 'weight': 'bold'}
        }
    )

    return fig


def plot_stopped_farmers_wave(df, theme='light'):
    """
    Segments farmers into 5 categories using Decision Tree Classifier and plots a horizontal bar graph.
    """
    plotly_theme = 'plotly_dark' if theme == 'dark' else 'plotly_white'
    outbound_df = df[df['Direction'].str.lower() == 'outbound'].copy()
    outbound_df = outbound_df[outbound_df['date'].notna()]
    outbound_df['Status'] = outbound_df['Status'].str.lower()
    outbound_df = outbound_df.sort_values(by=['Client Number', 'date', 'Time'])

    farmer_status = outbound_df.groupby('Client Number')['Status'].apply(list).to_dict()
    farmer_feedback = outbound_df.groupby('Client Number')['DTMF Filled'].apply(list).to_dict()

    data = []
    for farmer, statuses in farmer_status.items():
        feedbacks = farmer_feedback.get(farmer, [])
        total_calls = len(statuses)
        answered_positions = [i for i, s in enumerate(statuses) if s == 'answered']
        missed_positions = [i for i, s in enumerate(statuses) if s == 'missed']
        feedback_count = sum(feedbacks)

        # Segment Logic
        if len(answered_positions) == 0:
            segment = "Never Answered"
        elif len(answered_positions) == 1 and answered_positions[0] == 0:
            segment = "Answered First Call,Then Stopped"
        elif feedback_count == total_calls and len(answered_positions) == total_calls:
            segment = "Always Answered & Gave Feedback"
        elif len(answered_positions) >= 1 and len(missed_positions) >= 1 and abs(len(answered_positions) - len(missed_positions)) <= 1:
            segment = "Answered Sometimes,Missed Sometimes"
        elif answered_positions and max(answered_positions) < total_calls - 1:
            segment = "Stopped Answering After Initial Calls"
        elif missed_positions and min(missed_positions) == 0 and statuses[-1] == 'answered':
            segment = "Started Answering Later"
        else:
            segment = "Answered Sometimes,Missed Sometimes"

        data.append({
            'Client Number': farmer,
            'Total Calls': total_calls,
            'Answered Calls': len(answered_positions),
            'Missed Calls': len(missed_positions),
            'Feedback Count': feedback_count,
            'Segment': segment
        })

    farmer_df = pd.DataFrame(data)

    X = farmer_df[['Total Calls', 'Answered Calls', 'Missed Calls', 'Feedback Count']]
    y = farmer_df['Segment']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    model = DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Farmer Segment Model Accuracy: {accuracy:.4f}")

    # Segment Count
    segment_counts = farmer_df['Segment'].value_counts().sort_values()
    fig = go.Figure(go.Bar(
        x=segment_counts.values,
        y=segment_counts.index,
        orientation='h',
        marker_color=['#ffc815', '#888888','#d4a017', '#585858', '#f28e2c', '#a0a0a0'],
        text=segment_counts.values,
        textposition='auto'
    ))

    fig.update_layout(
        title={
            'text': 'Farmer Segments by Call Response Pattern',
            'font': {'family': "'Poppins', sans-serif", 'size': 16, 'weight': 'bold'},
            'x': 0.5,
            'xanchor': 'center'
        },
        xaxis_title='Number of Farmers',
        yaxis_title='Farmer Segment',
        template=plotly_theme,
        margin=dict(t=50, l=40, r=40, b=50)
    )
    return fig


def plot_time_feature_importance(df, theme='light', analysis_type='time'):
 

    plotly_theme = 'plotly_dark' if theme == 'dark' else 'plotly_white'

    outbound_df = df[(df['Direction'].str.lower() == 'outbound') & df['Time'].notna()].copy()
    outbound_df['Status'] = outbound_df['Status'].str.lower()
    outbound_df['Parsed Start Time'] = pd.to_datetime(outbound_df['Time'], errors='coerce')

    if analysis_type == 'time':
        outbound_df['Hour'] = outbound_df['Parsed Start Time'].dt.hour
        valid_df = outbound_df[outbound_df['Hour'].between(9, 21)]
        summary = valid_df.groupby(['Hour', 'Status']).size().unstack(fill_value=0).reset_index()
        summary['Total'] = summary['answered'] + summary['missed']
        summary['Answered Rate'] = summary['answered'] / summary['Total']
        top_categories = summary.sort_values('Answered Rate', ascending=False).head(2)['Hour'].tolist()
        x_labels = summary['Hour'].apply(lambda x: f"{x}:00")
        x_title = 'Hour of Day'
    else:
        outbound_df['Day'] = outbound_df['date'].dt.day_name()
        summary = outbound_df.groupby(['Day', 'Status']).size().unstack(fill_value=0).reset_index()
        summary['Total'] = summary['answered'] + summary['missed']
        summary['Answered Rate'] = summary['answered'] / summary['Total']
        weekdays = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        summary['Day'] = pd.Categorical(summary['Day'], categories=weekdays, ordered=True)
        summary = summary.sort_values('Day')
        top_categories = summary.sort_values('Answered Rate', ascending=False).head(1)['Day'].tolist()
        x_labels = summary['Day']
        x_title = 'Day of Week'

    uplift_factor = 0.2

    def simulate_row(row):
        if row[summary.columns[0]] in top_categories:
            extra_calls = int(row['Total'] * uplift_factor)
            answered_extra = extra_calls  
            return pd.Series({
                'WhatIf Answered': row['answered'] + answered_extra,
                'WhatIf Total': row['Total'] + extra_calls
            })
        else:
            return pd.Series({
                'WhatIf Answered': row['answered'],
                'WhatIf Total': row['Total']
            })

    whatif_df = summary.copy()
    whatif_df[['WhatIf Answered', 'WhatIf Total']] = whatif_df.apply(simulate_row, axis=1)
    whatif_df['WhatIf Answered Rate'] = 100 * whatif_df['WhatIf Answered'] / whatif_df['WhatIf Total']
    whatif_df['Answered Rate'] = 100 * whatif_df['answered'] / whatif_df['Total']

    before_total_answered = summary['answered'].sum()
    after_total_answered = whatif_df['WhatIf Answered'].sum()
    answered_uplift = after_total_answered - before_total_answered
    uplift_pct = 100 * answered_uplift / before_total_answered

    whatif_df['Answered Uplift %'] = (
        (whatif_df['WhatIf Answered'] - whatif_df['answered']) / whatif_df['answered'] * 100
    ).round(1)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x_labels, y=whatif_df['Answered Rate'],
        mode='lines+markers', name='Actual Answered Rate',
        line=dict(color='#ffc815', width=3, shape='spline'),
        hovertemplate=f"{x_title}: %{{x}}<br>Answered Rate: %{{y:.1f}}%<br>Total Calls: %{{customdata}}",
        customdata=whatif_df['Total']
    ))

    fig.add_trace(go.Scatter(
        x=x_labels, y=whatif_df['WhatIf Answered Rate'],
        mode='lines+markers', name='What-If Answered Rate',
        line=dict(color='#585858', width=3, dash='dash'),
        hovertemplate=(
            f"{x_title}: %{{x}}<br>"
            "What-If Answered Rate: %{y:.1f}%<br>"
            "Actual Total Calls: %{customdata[0]}<br>"
            "What-If Total Calls: %{customdata[1]}<br>"
            "Answered (Actual → What-If): %{customdata[2]} → %{customdata[3]}<br>"
            "Uplift: %{customdata[4]}%<extra></extra>"
        ),
        customdata=np.stack([
            whatif_df['Total'],
            whatif_df['WhatIf Total'],
            whatif_df['answered'],
            whatif_df['WhatIf Answered'],
            whatif_df['Answered Uplift %']
        ], axis=-1)
    ))

    fig.add_trace(go.Bar(
        x=x_labels,
        y=whatif_df['Total'],
        name='Total Calls (Actual)',
        marker_color='#a0a0a0',
        yaxis='y2',
        opacity=0.3,
        width=0.4
    ))

    top_label_text = ', '.join([str(x) for x in top_categories])
    rate_before = summary['Answered Rate'].mean() * 100
    rate_after = whatif_df['WhatIf Answered Rate'].mean()
    rate_gain = rate_after - rate_before

    annotation_text = (
        f"<b>What If Simulation:</b><br>"
        f"Increased calls by <b>{int(uplift_factor * 100)}%</b> in top {analysis_type} categories: <b>{top_label_text}</b><br>"
        f"Answered rate improved from <b>{rate_before:.1f}%</b> to <b>{rate_after:.1f}%</b> "
        f"(gain of <b>{rate_gain:.1f}%</b>)"
    )

    fig.update_layout(
        template=plotly_theme,
        title={
            'text': f'What If Analysis by {x_title}',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'family': "'Poppins', sans-serif", 'size': 16, 'weight': 'bold'}
        },
        xaxis_title=x_title,
        yaxis_title='Call Response Rate (%)',
        yaxis2=dict(
            title='Total Calls',
            overlaying='y',
            side='right',
            showgrid=False
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.95,
            xanchor="center",
            x=0.5,
            font=dict(size=12)
        ),
        annotations=[
            dict(
                text=annotation_text,
                showarrow=False,
                xref='paper', yref='paper',
                x=0.5, y=-0.30,
                xanchor='center',
                yanchor='top',
                font=dict(size=12, color='black' if theme == 'light' else 'white'),
                align='center'
            )
        ],
        margin=dict(t=60, l=40, r=40, b=155)
    )

    return fig

def plot_feature_importance_analysis(df, theme='light'):
   
    plotly_theme = 'plotly_dark' if theme == 'dark' else 'plotly_white'

    df['Answered'] = (df['Status'].str.lower() == 'answered').astype(int)
    df['Feedback'] = df['DTMF Filled'].astype(int)
    df['Answered_or_Feedback'] = ((df['Answered'] + df['Feedback']) > 0).astype(int)

    df['Hour'] = df['Time'].dt.hour
    df['Day'] = df['date'].dt.dayofweek
    df['State_Code'] = pd.factorize(df['Mapped State'])[0]
    df['Campaign_Code'] = pd.factorize(df['Campaign Name'])[0]
    df['Previous_Answered_Calls'] = df.groupby('Client Number')['Answered'].cumsum().shift(1).fillna(0)
    df['Past_Calls_Count'] = df.groupby('Client Number').cumcount()

    feature_cols = [
        'Hour', 'Day', 'State_Code', 'Campaign_Code',
        'Call Duration', 'Previous_Answered_Calls', 'Past_Calls_Count'
    ]

    feature_labels = [
        "Hour of Day", "Day of Week", "Farmer Region",
        "Campaign", "Call Duration of Answered Call",
        "Previous Answered Calls", "Number of Past Calls"
    ]

    X = df[feature_cols].fillna(0)
    y = df['Answered_or_Feedback']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Features Model Accuracy: {accuracy * 100:.2f}%")

    importances = model.feature_importances_ * 100
    colors = ['#888888','#f28e2c','#585858', '#a0a0a0','#ffc815', '#f28e2c', '#a0a0a0']

    answered_df = df[df['Answered'] == 1]
    hover_texts = []

    for idx, col in enumerate(feature_cols):
        importance_percent = importances[idx]
        description = ""

        if col == 'Previous_Answered_Calls':
            prev_ans = df[df[col] > 0]
            prev_missed = df[df[col] == 0]
            prev_ans_next_ans_rate = prev_ans['Answered'].mean() * 100
            prev_missed_next_ans_rate = prev_missed['Answered'].mean() * 100
            description = (
        "<b>Description:</b> Number of previous calls answered by the farmer.<br>"
        f"Farmers who answered previous calls answered again: {prev_ans_next_ans_rate:.0f}%.<br>"
    )


        elif col == 'Past_Calls_Count':
            median_calls = df[col].median()
            more_calls = df[df[col] > median_calls]
            fewer_calls = df[df[col] <= median_calls]
            description = (
                f"<b>Description:</b> Total number of past calls made to the farmer.<br>"
                f"> {int(median_calls)} past calls: {more_calls['Answered'].mean() * 100:.0f}% answered rate.<br>"
                f"≤ {int(median_calls)} calls: {fewer_calls['Answered'].mean() * 100:.0f}% answered rate."
            )

        elif col == 'Call Duration':
            avg_duration = answered_df['Call Duration'].mean()
            more_feedback = answered_df[answered_df['Call Duration'] >= avg_duration]
            description = (
                f"<b>Description:</b> Duration of the answered call.<br>"
                f"Calls longer than {avg_duration:.0f}s received more feedback: {more_feedback['Feedback'].sum()} feedbacks."
            )

        elif col == 'Campaign_Code':
            top_campaign = df.groupby('Campaign Name')['Answered'].mean().sort_values(ascending=False).index[0]
            answered_rate = df[df['Campaign Name'] == top_campaign]['Answered'].mean() * 100
            description = (
                f"<b>Description:</b> Campaign name associated with the call.<br>"
                f"Campaign '{top_campaign}' has the highest answered rate of {answered_rate:.0f}%."
            )

        elif col == 'State_Code':
            top_state = df.groupby('Mapped State')['Answered'].mean().sort_values(ascending=False).index[0]
            answered_rate = df[df['Mapped State'] == top_state]['Answered'].mean() * 100
            description = (
                f"<b>Description:</b> State where the farmer is located.<br>"
                f"State '{top_state}' leads with an answered rate of {answered_rate:.0f}%."
            )

        elif col == 'Hour':
            top_hour = df.groupby('Hour')['Answered'].mean().idxmax()
            answered_rate = df[df['Hour'] == top_hour]['Answered'].mean() * 100
            description = (
                f"<b>Description:</b> Hour of the day the call was made.<br>"
                f"Hour {top_hour}:00 shows the highest answered rate of {answered_rate:.0f}%."
            )

        elif col == 'Day':
            weekdays = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            top_day = df.groupby('Day')['Answered'].mean().idxmax()
            answered_rate = df[df['Day'] == top_day]['Answered'].mean() * 100
            description = (
                f"<b>Description:</b> Day of the week the call was made.<br>"
                f"{weekdays[top_day]} has the highest answered rate of {answered_rate:.0f}%."
            )

        hover_text = (
            f"<b>Importance:</b> {importance_percent:.1f}%<br>"
            f"<b>Feature:</b> {feature_labels[idx]}<br>"
            f"{description}"
        )
        hover_texts.append(hover_text)

    fig = go.Figure()
    for i, (importance, label, color, hover_text) in enumerate(zip(importances, feature_labels, colors, hover_texts)):
        fig.add_trace(go.Scatter(
            x=[0, importance],
            y=[label, label],
            mode='lines',
            line=dict(color=color, width=2),
            hoverinfo='skip',
            showlegend=False
        ))
        fig.add_trace(go.Scatter(
            x=[importance],
            y=[label],
            mode='markers',
            marker=dict(color=color, size=12),
            text=[f"{importance:.1f}%"],
            hovertext=hover_text,
            hoverinfo='text',
            showlegend=False
        ))

    fig.update_layout(
        template=plotly_theme,
        title={
            'text': 'Key Features Making Farmers Answer & Give Feedback',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'family': "'Poppins', sans-serif", 'size': 16, 'weight': 'bold'},
        },
        xaxis_title="Feature Importance (%)",
        yaxis_title="Factors",
        margin=dict(t=50, l=120, r=40, b=50)
    )

    return fig



def plot_scheduled_calls_farmers_answered_missed(df, theme='light', selected_number=None):
    """
    Plots Scheduled Call Number (1st, 2nd...) vs Farmers Answered & Missed per Call with detailed hover.
    """
    plotly_theme = 'plotly_dark' if theme == 'dark' else 'plotly_white'
    
    outbound_df = df[df['Direction'].str.lower() == 'outbound'].copy()
    outbound_df = outbound_df[outbound_df['date'].notna()]
    outbound_df['Status'] = outbound_df['Status'].str.lower()

    outbound_df = outbound_df.sort_values(by=['Client Number', 'date', 'Time'])
    
    outbound_df['Scheduled_Call_Number'] = outbound_df.groupby('Client Number').cumcount() + 1

    summary = outbound_df.groupby(['Scheduled_Call_Number', 'Status'])['Client Number'].nunique().unstack(fill_value=0).reset_index()
    summary['Total Farmers'] = summary.get('answered', 0) + summary.get('missed', 0)

    answered_stats = outbound_df[outbound_df['Status'] == 'answered'].groupby('Scheduled_Call_Number').agg(
        Total_Calls=('Call ID', 'count'),
        Answered_Calls=('Status', 'count'),
        Feedback_Count=('DTMF Filled', 'sum'),
        Avg_Answered_Duration=('Call Duration', 'mean')
    ).reset_index()

    missed_stats = outbound_df[outbound_df['Status'] == 'missed'].groupby('Scheduled_Call_Number').agg(
        Total_Calls=('Call ID', 'count'),
        Missed_Calls=('Status', 'count'),
        Avg_Missed_Duration=('Call Duration', 'mean')
    ).reset_index()

    summary = summary.merge(answered_stats, on='Scheduled_Call_Number', how='left')
    summary = summary.merge(missed_stats, on='Scheduled_Call_Number', how='left')

    if selected_number:
        summary = summary[summary['Scheduled_Call_Number'] == selected_number]
        
    fig = go.Figure()
    for status, color in zip(['answered', 'missed'], ['#ffc815', '#585858']):
        if status in summary.columns:
            if status == 'answered':
                custom_data = np.stack([
                    summary['Total Farmers'],
                    summary['Total_Calls'],
                    summary['Answered_Calls'],
                    summary['Feedback_Count'],
                    summary['Avg_Answered_Duration']
                ], axis=-1)
                hover_template = (
                    'Scheduled Call Number: %{x}<br>'
                    'Farmers Answered: %{y}<br>'
                    'Total Farmers: %{customdata[0]}<br>'
                    'Total Calls: %{customdata[1]}<br>'
                    'Answered Calls: %{customdata[2]}<br>'
                    'Feedback Count: %{customdata[3]}<br>'
                    'Avg Answered Duration: %{customdata[4]:.1f} sec<extra></extra>'
                )
            else:
                custom_data = np.stack([
                    summary['Total Farmers'],
                    summary['Total_Calls'],
                    summary['Missed_Calls'],
                    summary['Avg_Missed_Duration']
                ], axis=-1)
                hover_template = (
                    'Scheduled Call Number: %{x}<br>'
                    'Farmers Missed: %{y}<br>'
                    'Total Farmers: %{customdata[0]}<br>'
                    'Total Calls: %{customdata[1]}<br>'
                    'Missed Calls: %{customdata[2]}<br>'
                    'Avg Missed Duration: %{customdata[3]:.1f} sec<extra></extra>'
                )

            fig.add_trace(go.Bar(
                x=summary['Scheduled_Call_Number'],
                y=summary[status],
                name=f'Farmers {status.capitalize()}',
                marker_color=color,
                customdata=custom_data,
                hovertemplate=hover_template
            ))

    fig.update_layout(
        title={
            'text': 'Farmers Answered & Missed per Scheduled Call Number',
            'font': {'family': "'Poppins', sans-serif", 'size': 16, 'weight': 'bold'},
            'x': 0.5,
            'xanchor': 'center'
        },
        xaxis=dict(
            title='Scheduled Call Number',
            tickmode='linear',
            tick0=1,
            dtick=1
        ),
        yaxis_title='Number of Farmers',
        barmode='group',
        template=plotly_theme,
        margin=dict(t=60, l=40, r=40, b=50),
    )

    return fig

def plot_scheduled_calls_farmers_answered_missed(df, theme='light', selected_number=None):

    plotly_theme = 'plotly_dark' if theme == 'dark' else 'plotly_white'
    
    outbound_df = df[df['Direction'].str.lower() == 'outbound'].copy()
    outbound_df = outbound_df[outbound_df['date'].notna()]
    outbound_df['Status'] = outbound_df['Status'].str.lower()

    outbound_df = outbound_df.sort_values(by=['Client Number', 'date', 'Time'])
    outbound_df['Scheduled_Call_Number'] = outbound_df.groupby('Client Number').cumcount() + 1

    stats = outbound_df.groupby(['Scheduled_Call_Number', 'Status']).agg(
        Farmers=('Client Number', 'nunique'),
        Avg_Duration=('Call Duration', 'mean'),
        Feedback_Count=('DTMF Filled', lambda x: (x == 1).sum())
    ).reset_index()

    stats_dict = {(row['Scheduled_Call_Number'], row['Status']): row for _, row in stats.iterrows()}

    summary = outbound_df.groupby(['Scheduled_Call_Number', 'Status'])['Client Number'].nunique().unstack(fill_value=0).reset_index()
    summary['Total Farmers'] = summary.get('answered', 0) + summary.get('missed', 0)

    if selected_number:
        summary = summary[summary['Scheduled_Call_Number'] == selected_number]
        
    fig = go.Figure()
    for status, color in zip(['answered', 'missed'], ['#ffc815', '#585858']):
        if status in summary.columns:
            hovertexts = []
            for call_num, total_farmers in zip(summary['Scheduled_Call_Number'], summary['Total Farmers']):
                key = (call_num, status)
                if key in stats_dict:
                    row = stats_dict[key]
                    if status == 'answered':
                        text = (
                            f"Scheduled Call Number: {call_num}<br>"
                            f"Total Farmers in Call: {total_farmers}<br>"
                            f"Farmers Answered: {row['Farmers']}<br>"
                            f"Total Feedbacks: {row['Feedback_Count']}<br>"
                            f"Avg Answered Call Duration: {row['Avg_Duration']:.0f}s<br>"
                            
                        )
                    else:
                        text = (
                            f"Scheduled Call Number: {call_num}<br>"
                            f"Total Farmers in Call: {total_farmers}<br>"
                            f"Farmers Missed: {row['Farmers']}<br>"
                            f"Avg Missed Call Duration: {row['Avg_Duration']:.0f}s<br>"
                        )
                else:
                    text = f"Scheduled Call Number: {call_num}<br>No data"

                hovertexts.append(text)

            fig.add_trace(go.Bar(
                x=summary['Scheduled_Call_Number'],
                y=summary[status],
                name=f'Farmers {status.capitalize()}',
                marker_color=color,
                hovertext=hovertexts,
                hoverinfo='text'
            ))
            
            max_call_num = summary['Scheduled_Call_Number'].max()

            fig.update_layout(
            title={
            'text': 'Farmers Answered & Missed per Scheduled Call Number',
            'font': {'family': "'Poppins', sans-serif", 'size': 16, 'weight': 'bold'},
            'x': 0.5,
            'xanchor': 'center'
    },
            xaxis=dict(
            title='Scheduled Call Number',
            tickmode='linear',
            tick0=1,
            dtick=1,
            tickangle=0,
            showgrid=True,
            range=[1, max_call_num + 1], 
            fixedrange=False             
    ),
            yaxis=dict(
        title='Number of Farmers',
        fixedrange=True            
    ),
            barmode='group',
            template=plotly_theme,
            margin=dict(t=60, l=40, r=40, b=50),
            dragmode='pan'          
)
            
    return fig


   

def plot_campaign_performance(df, theme='light', min_calls_threshold=10):
    plotly_theme = 'plotly_dark' if theme == 'dark' else 'plotly_white'

    categories = {
        'Campaign Name': 'Campaign',
        'Mapped State': 'State',
        'Mapped District': 'District',
        'Mapped Taluk': 'Block',
        'Mapped Village': 'Village'
    }

    df_outbound = df[df['Direction'].str.lower() == 'outbound'].copy()
    top_regions = []
    hover_details = []
    all_scores = []

    scaler = MinMaxScaler()

    for region, label in categories.items():
        grouped = df_outbound.groupby(region).agg(
            Farmers=('Client Number', 'nunique'),
            Total_Calls=('Status', 'count'),
            Answered=('Status', lambda x: (x == 'answered').sum()),
            Feedback=('dtmf_input', lambda x: x.notna().sum())
        ).reset_index()

        answered_df = df_outbound[df_outbound['Status'].str.lower() == 'answered']
        avg_dur = answered_df.groupby(region)['call_duration'].mean().reset_index(name='Avg_Duration')
        summary = pd.merge(grouped, avg_dur, on=region, how='left').fillna(0)

        summary = summary[summary['Total_Calls'] >= min_calls_threshold]
        if summary.empty:
            continue

        summary['Answered Rate'] = summary['Answered'] / summary['Total_Calls']
        summary['Feedback Rate'] = summary.apply(lambda row: row['Feedback'] / row['Answered'] if row['Answered'] > 0 else 0, axis=1)
        summary['Farmers_Norm'] = scaler.fit_transform(summary[['Farmers']])

        reliability_factor = np.log1p(summary['Total_Calls']) / np.log1p(summary['Total_Calls'].max())
        summary['Score'] = (
        (0.4 * summary['Answered Rate'] +
        0.3 * summary['Feedback Rate'] +
        0.2 * summary['Avg_Duration'] / summary['Avg_Duration'].max() +
        0.1 * summary['Farmers_Norm']) * reliability_factor
)
        all_scores.extend(summary['Score'].tolist())

        top_row = summary.sort_values('Score', ascending=False).iloc[0]
        top_regions.append(f"{label}: {top_row[region]}")

        hover_details.append(
            f"<b>{label}: {top_row[region]}</b><br>"
            f"Total Farmers: {int(top_row['Farmers'])}<br>"
            f"Total Calls: {int(top_row['Total_Calls'])}<br>"
            f"Answered Rate: {top_row['Answered Rate'] * 100:.1f}%<br>"
            f"Feedback Rate: {top_row['Feedback Rate'] * 100:.1f}%<br>"
            f"Avg Duration: {top_row['Avg_Duration']:.1f} sec<br>"
        )

    if not top_regions:
        print("No regions met the minimum call threshold.")
        return go.Figure()

    all_scores = np.array(all_scores)
    score_std = all_scores.std()
    score_mean = all_scores.mean()
    score_max = all_scores.max()
    max_gap_pct = ((score_max - score_mean) / score_mean) * 100 if score_mean != 0 else 0

    print("\nRegional Scoring Metrics:")
    print(f"Score Standard Deviation: {score_std:.4f}")
    print(f"Mean Score: {score_mean:.4f}")
    print(f"Max Score: {score_max:.4f}")
    print(f"Max vs Mean Score Gap: {max_gap_pct:.2f}%\n")

    fig = go.Figure(go.Treemap(
    labels=top_regions,
    parents=[""] * len(top_regions),  
    values=[1] * len(top_regions),
    textinfo='label',
    hovertext=hover_details,
    hoverinfo='text',
    marker=dict(colors=['#888888', '#585858', '#a0a0a0', '#ffc815', '#a0a0a0']),
    textfont=dict(
        family="'Poppins Bold', sans-serif",
        size=14, 
        color='black'
    )
))

    fig.update_layout(
    template=plotly_theme,
    title={
        'text': 'Top Performing Campaign & Regions',
        'x': 0.5,
        'xanchor': 'center',
        'font': {'family': "'Poppins', sans-serif", 'size': 16, 'weight': 'bold'}
    },
    margin=dict(t=50, l=20, r=20, b=50)
)

    return fig

def plot_inbound_call_behavior(df, theme='light'):
    """
    Shows Inbound vs Outbound Call Volume by Hour (Wave Graph).
    """
    plotly_theme = 'plotly_dark' if theme == 'dark' else 'plotly_white'
    
    # Prepare data
    df['Hour'] = df['Time'].dt.hour
    inbound_df = df[df['Direction'].str.lower() == 'inbound']
    outbound_df = df[df['Direction'].str.lower() == 'outbound']
    
    inbound_summary = inbound_df.groupby('Hour')['Call ID'].count().reset_index(name='Inbound_Calls')
    outbound_summary = outbound_df.groupby('Hour')['Call ID'].count().reset_index(name='Outbound_Calls')
    
    hourly_summary = pd.merge(inbound_summary, outbound_summary, on='Hour', how='outer').fillna(0).sort_values('Hour')

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=hourly_summary['Hour'],
        y=hourly_summary['Inbound_Calls'],
        mode='lines+markers',
        name='Inbound Calls',
        line=dict(color='#ffc815', width=2, shape='spline'),
        fill='tozeroy',
        yaxis='y1'
    ))

    fig.add_trace(go.Scatter(
        x=hourly_summary['Hour'],
        y=hourly_summary['Outbound_Calls'],
        mode='lines+markers',
        name='Outbound Calls',
        line=dict(color='#585858', width=2, shape='spline'),
        fill='tozeroy',
        yaxis='y1'
    ))

    fig.update_layout(
        template=plotly_theme,
        title={
            'text': 'Hourly Call Distribution: Inbound vs Outbound',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'family': "'Poppins', sans-serif", 'size': 16, 'weight': 'bold'}
        },
        xaxis_title='Hour of Day',
        yaxis_title='Number of Calls',
        legend_title='Call Direction',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.95,
            xanchor="center",
            x=0.5,
            font=dict(size=12)
        ),
        margin=dict(t=50, l=20, r=20, b=50)
    )

    return fig


from sentence_transformers import SentenceTransformer, util
from transformers import BertTokenizer, BertForSequenceClassification
import torch
import spacy

# Load NLP models
nlp = spacy.load("en_core_web_sm")
semantic_model = SentenceTransformer('paraphrase-MiniLM-L6-v2')
print("spaCy and SentenceTransformer loaded successfully.")

# Load BERT Model for Intent Classification
bert_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
bert_model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=11)
print("BERT Intent Classifier loaded successfully.")

CONFIDENCE_THRESHOLD = 40

INTENT_LABELS = [
    'TOTAL_CALLS', 'TOTAL_OUTBOUND', 'TOTAL_INBOUND', 'TOTAL_CAMPAIGNS',
    'TOTAL_STATES', 'TOP_ANSWERED_STATE', 'TOP_ANSWERED_DISTRICT',
    'TOTAL_FEEDBACK', 'AVERAGE_CALL_DURATION', 'AVG_ANSWERED_DURATION', 'TOTAL_FARMERS'
]

auto_questions = [
    "Total calls", "Outbound calls count", "Inbound calls count",
    "Average call duration", "Total farmers reached", "State with most answered calls",
    "State with highest missed rate", "Total feedback count", "Total campaigns",
    "Total states"
]
question_embeddings = semantic_model.encode(auto_questions)

def get_unique_entities(df):
    return {
        'states': df['Mapped State'].dropna().unique().tolist(),
        'districts': df['Mapped District'].dropna().unique().tolist(),
    }

def extract_entities(user_query, entities_dict):
    doc = nlp(user_query.lower())
    found_state = next((state for state in entities_dict['states'] if state.lower() in user_query.lower()), None)
    found_district = next((district for district in entities_dict['districts'] if district.lower() in user_query.lower()), None)
    return found_state, found_district

def predict_intent(user_query):
    inputs = bert_tokenizer(user_query, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = bert_model(**inputs)
    logits = outputs.logits
    predicted_class = torch.argmax(logits).item()
    confidence = torch.softmax(logits, dim=1)[0][predicted_class].item() * 100
    return INTENT_LABELS[predicted_class], confidence

def generate_answers(df):
    return [
        f"Total Calls: {len(df)}",
        f"Outbound Calls: {df[df['Direction'].str.lower() == 'outbound'].shape[0]}",
        f"Inbound Calls: {df[df['Direction'].str.lower() == 'inbound'].shape[0]}",
        f"Average Call Duration: {df['Call Duration'].mean():.2f} sec",
        f"Total Farmers: {df['Client Number'].nunique()}",
        f"Top Answered State: {df[df['Status'].str.lower() == 'answered']['Mapped State'].value_counts().idxmax()}",
        f"State with Highest Missed Rate: {df[df['Status'].str.lower() == 'missed']['Mapped State'].value_counts().idxmax()}",
        f"Total Feedback Count: {df[(df['Direction'].str.lower() == 'outbound') & (df['DTMF Filled'].isin([1,2]))].shape[0]}",
        f"Total Campaigns: {df['Campaign Name'].nunique()}",
        f"Total States: {df['Mapped State'].nunique()}"
    ]

def chatbot_query_response(user_query, df):
    entities_dict = get_unique_entities(df)
    found_state, found_district = extract_entities(user_query, entities_dict)

    predicted_intent, intent_confidence = predict_intent(user_query)
    response = ""
    chat_confidence = None

    if intent_confidence >= 60:
        if predicted_intent == 'TOTAL_CALLS':
            response = f"Total Calls: {len(df)}"
        elif predicted_intent == 'TOTAL_OUTBOUND':
            response = f"Outbound Calls: {df[df['Direction'].str.lower() == 'outbound'].shape[0]}"
        elif predicted_intent == 'TOTAL_INBOUND':
            response = f"Inbound Calls: {df[df['Direction'].str.lower() == 'inbound'].shape[0]}"
        elif predicted_intent == 'TOTAL_CAMPAIGNS':
            response = f"Total Campaigns: {df['Campaign Name'].nunique()}"
        elif predicted_intent == 'TOTAL_STATES':
            response = f"Total States: {df['Mapped State'].nunique()}"
        elif predicted_intent == 'TOP_ANSWERED_STATE':
            state = df[df['Status'].str.lower() == 'answered']['Mapped State'].value_counts().idxmax()
            response = f"Top Answered State: {state}"
        elif predicted_intent == 'TOP_ANSWERED_DISTRICT':
            district = df[df['Status'].str.lower() == 'answered']['Mapped District'].value_counts().idxmax()
            response = f"Top Answered District: {district}"
        elif predicted_intent == 'TOTAL_FEEDBACK':
            feedback_count = df[(df['Direction'].str.lower() == 'outbound') & (df['DTMF Filled'].isin([1, 2]))].shape[0]
            response = f"Total Feedback Count: {feedback_count}"
        elif predicted_intent == 'AVERAGE_CALL_DURATION':
            avg_duration = df['Call Duration'].mean()
            response = f"Average Call Duration: {avg_duration:.2f} sec"
        elif predicted_intent == 'AVG_ANSWERED_DURATION':
            avg_ans = df[df['Status'].str.lower() == 'answered']['Call Duration'].mean()
            response = f"Average Answered Call Duration: {avg_ans:.2f} sec"
        elif predicted_intent == 'TOTAL_FARMERS':
            response = f"Total Farmers: {df['Client Number'].nunique()}"
        else:
            response = "Intent recognized but not handled yet."

    else:
        query_embedding = semantic_model.encode(user_query)
        similarities = util.cos_sim(query_embedding, question_embeddings)
        best_idx = torch.argmax(similarities).item()
        chat_confidence = similarities[0][best_idx].item() * 100

        answers = generate_answers(df)
        if chat_confidence >= CONFIDENCE_THRESHOLD:
            response = answers[best_idx]
        else:
            response = "Sorry, I couldn't understand your question. Could you ask different Question"

    if found_state:
        count = df[df['Mapped State'].str.lower() == found_state.lower()].shape[0]
        response += f"\nAdditional Info: Total calls in {found_state}: {count}"

    if found_district:
        count = df[df['Mapped District'].str.lower() == found_district.lower()].shape[0]
        response += f"\nAdditional Info: Total calls in district {found_district}: {count}"

    if chat_confidence:
        response += f"\nChat Confidence: {chat_confidence:.1f}%"
    response += f"\nIntent Confidence: {intent_confidence:.1f}%"

    return response

#APP LAYOUT
app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.BOOTSTRAP,
        "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css"
    ],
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
        html.H1("Strive Call Analytics Dashboard", 
        id='dashboard-header',
        style={
            'textAlign': 'center', 
            'marginTop':'20px',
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
    'color': 'white',  
    'fontFamily': "'Poppins', sans-serif",
    'textShadow': '1px 1px 2px rgba(0,0,0,0.4)', 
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


html.Div([
    dcc.Loading(
        id="loading-stat-cards",
        type="circle",
        children=html.Div(id='session-summary-box')  
    )
], style={'marginTop': '10px'}),
   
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
  dbc.Col(
    [
        
        dbc.Input(
            id='scheduled-call-input',
            type='number',
            min=1,
            step=1,
            placeholder='Enter Scheduled Call Number',
            style={'marginBottom': '12px', 'width': '100%'}
        ),
        dbc.Button(
        "Filter Call", id='filter-call-btn', n_clicks=0,
        style={'width': '30%', 'marginBottom': '8px', 'backgroundColor': '#585858', 'color': 'white'}
        ),
        dcc.Loading(
            id="loading-sheduled-fig",
            type="circle",
            children=dcc.Graph(id='sheduled-calls-fig', style={'height': '370px', 'width': '100%'})
        )
    ],
    width=4,
    style={'padding': '5px'}
),


    dbc.Col([
        dcc.Loading(
            id="funnel-loading",
            type="circle",
            children=[
                dcc.Graph(id='funnel-graph', figure=create_funnel_chart(df),
                          style={'height': '450px', 'marginTop': '10px','width': '100%'})
            ]
        )
    ], width=4, style={
        'padding': '5px'
    }),


    dbc.Col([
        html.Div([
        dcc.Tabs(
    id='region-type-tabs',
    value='Village',
    parent_className='custom-tabs',
    className='custom-tabs-container',
    style={'border': 'none' ,'width': '100%'},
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
            'transition': 'all 0.3s ease' 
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
            'transition': 'all 0.3s ease'  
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
                children=dcc.Graph(id='top-5-region-graph', config={'displayModeBar': False},
                                   style={'height': '400px', 'marginTop': '10px', 'width': '100%'})
            )
        ])
    ], width=4, style={'padding': '5px'}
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
            id="time-based-loading",
            type="circle",
            children=[
                dcc.Graph(id='time-based-graph', style={'height': '450px','marginTop': '10px', 'width': '100%'})
            ]
        )
    ], width=4, style={
        'padding': '5px',
    }),
    
    dbc.Col(
    [
        dcc.Dropdown(
            id='analysis-type-dropdown',
            options=[
                {'label': 'Time', 'value': 'time'},
                {'label': 'Day', 'value': 'day'}
            ],
            value='time',  
            clearable=False,
            style={'width': '50%', 'marginBottom': '12px'}
        ),
        dcc.Loading(
            id="loading-plot-based-graph",
            type="circle",
            children=dcc.Graph(id='plot-based-graph', style={'height': '450px','marginTop': '10px','width': '100%'})
        ),
    ],
    width=8,
    style={'padding': '5px'}
),
   
], className="g-0", style={
    'marginTop': '10px',
    'marginLeft': '0',
    'marginRight': '0',
    'width': '100%',
    'boxSizing': 'border-box'
}),
    dbc.Row([
    dbc.Col(
        dcc.Loading(
            id="loading-features-calls-fig",
            type="circle",
            children=dcc.Graph(id='features-calls-fig', style={'height': '370px', 'width': '100%'})
        ),
        width=4,
        style={'padding': '5px'}
    ),  
      
    dbc.Col(
        dcc.Loading(
            id="loading-inbound-pattern-fig",
            type="circle",
            children=dcc.Graph(id='inbound-pattern-fig', style={'height': '370px', 'width': '100%'})
        ),
        width=4,
        style={'padding': '5px'}
    ),
    
    dbc.Col(
        dcc.Loading(
            id="loading-top-campaign-fig",
            type="circle",
            children=dcc.Graph(id='top-campaign-fig', style={'height': '370px', 'width': '100%'})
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
           
dbc.Row([
    dbc.Col([
        dcc.Loading(
            id='loading-prediction-graph',
            type='circle',
            children=[
                dcc.Graph(id='prediction-line-graph', style={'height': '420px'})
            ]
        )
    ], width=12, style={
        'padding': '10px'
    })
]),
html.Div([
    html.Div([
        dbc.Button(html.I(className="fas fa-comments"),
                   id="open-chat",
                   size="lg",
                   style={
                       "border-radius": "50%",
                       "width": "55px",
                       "height": "55px",
                       "box-shadow": "0 4px 12px rgba(0, 0, 0, 0.2)",
                       "fontSize": "20px"
                   }),
        dbc.Tooltip(
            "Chat with Analytics Bot",
            target="open-chat",
            placement="left",
        )
    ], style={
        'position': 'fixed',
        'bottom': '25px',
        'right': '25px',
        'zIndex': '9999'
    }),

    dbc.Modal([
        dbc.ModalHeader([
            html.I(className="fas fa-robot", style={'marginRight': '10px', 'color': '#585858'}),
            "Analytics Chat Assistant"
        ], style={
            "font-weight": "bold", "font-size": "18px"
        }),

        dbc.ModalBody([
            html.Div(id="chat-history", style={
                'backgroundColor': '#f1f1f1',
                'padding': '15px',
                'borderRadius': '10px',
                'height': '400px',
                'overflowY': 'auto',
                'marginBottom': '15px',
                'fontSize': '15px',
                'color': '#333'
            }),

            html.Div([
                dbc.Input(
                    id="chat-input",
                    placeholder="Type your message here...",
                    type="text",
                    debounce=True,
                    n_submit=0, 
                    style={
                        "border-radius": "20px",
                        "padding": "12px 20px",
                        "fontSize": "15px",
                        "flexGrow": 1
                    }
                ),
                dbc.Button(
                    html.I(className="fas fa-paper-plane"),
                    id="ask-btn",
                    color="primary",
                    style={
                        "border-radius": "50%",
                        "width": "45px",
                        "height": "45px",
                        "marginLeft": "8px",
                        "fontSize": "16px",
                        "backgroundColor": "#585858",
                        "box-shadow": "0 4px 12px rgba(0,0,0,0.2)"
                    }
                )
            ], style={"display": "flex", "alignItems": "center"})
        ])
    ], id="chat-modal", is_open=False, size="md", style={'maxHeight': '80vh', 'overflowY': 'auto'})
])
    ]
    )]
    )]
)
@app.callback(
    [Output("chat-modal", "is_open"),
     Output("chat-history", "children"),
     Output("chat-input", "value")],
    [Input("open-chat", "n_clicks"),
     Input("ask-btn", "n_clicks"),
     Input("chat-input", "n_submit")],  
    [State("chat-modal", "is_open"),
     State("chat-input", "value"),
     State("chat-history", "children")],
    prevent_initial_call=True
)
def handle_chat(open_clicks, ask_clicks, input_submit, is_open, user_query, chat_history):
    ctx = dash.callback_context

    if not ctx.triggered:
        raise dash.exceptions.PreventUpdate

    triggered_id = ctx.triggered[0]['prop_id'].split('.')[0]

    if triggered_id == "open-chat":
        default_message = html.Div(
            "Bot: Hello! How can I assist you with the call analytics today?", 
            style={'textAlign': 'left', 'margin': '5px 0'}
        )
        return True, [default_message], ""

    elif triggered_id in ["ask-btn", "chat-input"]:
        if not user_query or user_query.strip() == "":
            return is_open, chat_history, ""

        try:
            response = chatbot_query_response(user_query.strip(), df)
            new_history = chat_history if chat_history else []
            new_history += [
                html.Div(f"You: {user_query}", style={
                    'textAlign': 'right',
                    'fontWeight': 'bold',
                    'margin': '5px 0'
                }),
                html.Div(f"Bot: {response}", style={
                    'textAlign': 'left',
                    'margin': '5px 0'
                })
            ]
            return is_open, new_history, ""

        except Exception as e:
            new_history = chat_history + [html.Div(f"Error: {str(e)}")]
            return is_open, new_history, ""

    return is_open, chat_history, ""

@app.callback(
    Output('sheduled-calls-fig', 'figure', allow_duplicate=True),
    Input('filter-call-btn', 'n_clicks'),
    Input('scheduled-call-input', 'value'),
    State('theme-store', 'data'),
    prevent_initial_call=True
)
def update_graph(n_clicks, selected_number, theme):
    if selected_number is None:
        fig = plot_scheduled_calls_farmers_answered_missed(df, theme=theme, selected_number=None)
    else:
        fig = plot_scheduled_calls_farmers_answered_missed(df, theme=theme, selected_number=selected_number)

    return fig

        
@app.callback(
    Output('filter-container', 'style'),
    Input('campaign-dropdown', 'value'),
    prevent_initial_call=False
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
    if triggered == 'clear-filters-btn':
        return None, campaign_options, None, state_options

    elif triggered == 'campaign-dropdown' and campaign_value:
        matching = df[df['Campaign Name'] == campaign_value]
        matched_state = matching['Mapped State'].iloc[0] if not matching.empty else None
        return campaign_value, campaign_options, matched_state, [{'label': matched_state, 'value': matched_state}] if matched_state else state_options

    elif triggered == 'state-dropdown' and state_value:
        matching = df[df['Mapped State'] == state_value]
        campaigns_in_state = sorted(matching['Campaign Name'].dropna().unique())
        filtered_campaign_options = [{'label': c, 'value': c} for c in campaigns_in_state]
        matched_campaign = campaigns_in_state[0] if len(campaigns_in_state) == 1 else None
        return matched_campaign, filtered_campaign_options, state_value, state_options

    return None, campaign_options, None, state_options



@app.callback(
    Output('dashboard-header', 'style'),
    Input('theme-store', 'data'),
    prevent_initial_call=True
)
def update_header_style(theme):
    color = 'white' if theme == 'dark' else '#333'
    return {
        'textAlign': 'center',
        'marginBottom': '40px',
        'fontFamily': "'Poppins', sans-serif",
        'fontWeight': 'bold',
        'fontSize': '30px',
        'color': color
    }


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
#CALL BACK FOR THE PREDICTION LINE

@app.callback(
    Output('prediction-line-graph', 'figure'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value'),
    Input('theme-store', 'data')
)
def update_prediction_graph(start_date, end_date, campaign, state, district, block, village,theme):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()  
    return generate_forecast_summary(dff,theme)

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
    
    fig, _ = get_top_regions_figure(filtered_df, selected_region,theme)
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
    Input('village-dropdown', 'value'),
    Input('theme-store', 'data')

)
def update_call_duration_fig(start_date, end_date,campaign,state, district, block, village,theme):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return generate_call_duration_fig(dff,theme)

# CALL BACK FOR THE RING DURATION

@app.callback(
    Output('ring-duration-fig', 'figure'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value'),
    Input('theme-store', 'data')

)
def update_ring_duration_fig(start_date, end_date,campaign, state, district, block, village,theme):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return generate_ring_duration_fig(dff,theme)

# CALL BACKS FOR THE ALL ANSWERED VS ALL MISSED 
@app.callback(
    Output('cluster-fig', 'figure'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value'),
    Input('theme-store', 'data')

)
def update_cluster_fig(start_date, end_date,campaign,state, district, block, village,theme):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return generate_farmer_cluster_bar(dff, theme)
    

# CALL BACKS FOR THE FAILED OUTBOUND AND THE FAILED FEEDBACK

@app.callback(
    Output('feedback-failed-fig', 'figure'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value'),
    Input('theme-store', 'data')

)
def update_failed_feedback_fig(start_date, end_date, campaign,state, district, block, village,theme):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return generate_failed_feedback_outbound_fig(dff,theme)


# CALL BACKS FOR THE INBOUND TRIGGER 

@app.callback(
    Output('inbound-triggered-fig', 'figure'),  
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value'),
    Input('theme-store', 'data')

)
def update_inbound_trigger_fig(start_date, end_date,campaign, state, district, block, village,theme):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return generate_inbound_trigger_fig(dff,theme)

# CALL BACK FOR THE FUNNEL GRAPH 
@app.callback(
    Output('funnel-graph', 'figure'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value'),
    Input('theme-store', 'data')

)
def update_funnel_chart_fig(start_date, end_date,campaign, state, district, block, village,theme):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return create_funnel_chart(dff,theme)

# CALL BACK FOR THE SEGEMENTATION OF THE FARMERS 

@app.callback(
    Output('pie-fig', 'figure'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value'),
    Input('theme-store', 'data')

)
def update_segement_farmers_fig(start_date, end_date, campaign,state, district, block, village,theme):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return segment_farmers_by_call_response(dff,theme)

#CALL BACK FOR THE TIME BASED GRAPH

@app.callback(
    Output('time-based-graph', 'figure'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value'),
    Input('theme-store', 'data')

)
def update_stopped_farmers_fig(start_date, end_date, campaign,state, district, block, village,theme):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return plot_stopped_farmers_wave(dff, theme)

# CALL BACK FOR THE WHAT-IF GRAPH


@app.callback(
    Output('plot-based-graph', 'figure'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value'),
    Input('analysis-type-dropdown', 'value'),
    Input('theme-store', 'data')
)
def update_combined_plot(start_date, end_date, campaign, state, district, block, village, analysis_type, theme):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return plot_time_feature_importance(dff, theme, analysis_type)

    
# SHEDULED CALLS PER FARMER ANSWERED VS MISSED 
    
@app.callback(
    Output('sheduled-calls-fig', 'figure'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value'),
    Input('theme-store', 'data')

)
def update_scheduled_calls_answered_missed_fig(start_date, end_date, campaign,state, district, block, village,theme):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return plot_scheduled_calls_farmers_answered_missed(dff,theme)

#CALL BACK FOR FEATURE BASED ANSWERING THE CALL

@app.callback(
    Output('features-calls-fig', 'figure'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value'),
    Input('theme-store', 'data')

)
def update_plot_feature_importance_analysis_fig(start_date, end_date, campaign,state, district, block, village,theme):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return plot_feature_importance_analysis(dff, theme)

#CALL BACK FOR THE TOP CAMPAIGN AND THE REGIONS
    
@app.callback(
    Output('top-campaign-fig', 'figure'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value'),
    Input('theme-store', 'data')

)
def update_plot_campaign_performance_fig(start_date, end_date, campaign,state, district, block, village,theme):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return plot_campaign_performance(dff, theme)

#CALL BACK FOR THE INBOUND CALL PATTERN

@app.callback(
    Output('inbound-pattern-fig', 'figure'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value'),
    Input('theme-store', 'data')

)
def update_plot_inbound_call_behavior_fig(start_date, end_date, campaign,state, district, block, village,theme):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return go.Figure()
    return plot_inbound_call_behavior(df, theme)

#CALL BACK FOR THE CARDS INFORMATION   

@app.callback(
    Output('session-summary-box', 'children'),
    Input('date-range-picker', 'start_date'),
    Input('date-range-picker', 'end_date'),
    Input('campaign-dropdown', 'value'),
    Input('state-dropdown', 'value'),
    Input('district-dropdown', 'value'),
    Input('taluk-dropdown', 'value'),
    Input('village-dropdown', 'value'),

)
def update_cards(start_date, end_date, campaign, state, district, block, village):
    dff = filter_data(df, start_date, end_date, campaign, state, district, block, village)
    if dff.empty:
        return html.Div("No data available")
    
    stats = get_top_answered_missed_stats(dff)
    
    Cards = dbc.Row([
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

    return Cards



if __name__ == '__main__':
    app.run(debug=True) 
    
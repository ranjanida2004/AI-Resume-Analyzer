import PyPDF2
import pandas as pd
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import gradio as gr
import os

# Download NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

# Global Dataset Load
dataset_path = r"C:\Users\academytraining\Documents\My Data Sources\Ranjani\AI resume analyzer\jobs_dataset.csv"
if os.path.exists(dataset_path):
    jobs_df = pd.read_csv(dataset_path)
    job_roles = sorted(jobs_df['job_role'].unique().tolist())
else:
    job_roles = ["Dataset not found"]
    jobs_df = pd.DataFrame()

# ================================
# UTILITY FUNCTIONS
# ================================

def extract_text_from_pdf(file_path):
    text = ""
    try:
        with open(file_path, "rb") as file:
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                text += page.extract_text()
    except Exception as e:
        return f"Error extracting text: {str(e)}"
    return text

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    words = text.split()
    stop_words = set(stopwords.words('english'))
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

def get_skill_analysis(resume, job_skills):
    resume_words = set(clean_text(resume).split())
    job_skills_list = [skill.strip().lower() for skill in job_skills.split(',')]
    
    present_skills = []
    missing_skills = []
    
    for skill in job_skills_list:
        found = False
        for word in resume_words:
            if skill in word or word in skill:
                found = True
                break
        if found:
            present_skills.append(skill)
        else:
            missing_skills.append(skill)
    
    return present_skills, missing_skills

def analyze_resume(pdf_file, selected_job):
    if pdf_file is None:
        return "⚠️ Please upload a resume PDF file."
    
    if jobs_df.empty:
        return "⚠️ Dataset not found."
    
    resume_text = extract_text_from_pdf(pdf_file.name)
    if resume_text.startswith("Error"):
        return f"❌ File Error: {resume_text}"
    
    clean_resume = clean_text(resume_text)
    
    job_match = jobs_df[jobs_df['job_role'] == selected_job]
    if job_match.empty:
        return f"⚠️ Job role '{selected_job}' not found."
    
    job_skills = job_match.iloc[0]['skills']
    
    all_texts = [clean_resume, job_skills]
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    
    resume_vector = tfidf_matrix[0:1]
    job_vector = tfidf_matrix[1:2]
    
    similarity_score = cosine_similarity(resume_vector, job_vector)[0][0]
    match_score = round(similarity_score * 100, 2)
    
    present_skills, missing_skills = get_skill_analysis(resume_text, job_skills)
    
    matched_count = len(present_skills)
    missing_count = len(missing_skills)
    
    # Color based on score
    if match_score >= 70:
        color = "#22c55e"  # Green
        emoji = "🎉"
    elif match_score >= 50:
        color = "#f59e0b"  # Orange
        emoji = "💪"
    else:
        color = "#ef4444"  # Red
        emoji = "📚"
    
    # Create colorful HTML output
    result = f"""
<div style="font-family: Arial, sans-serif; padding: 20px;">
    
    <!-- Title Section -->
    <div style="text-align: center; margin-bottom: 30px;">
        <h1 style="color: #4F46E5; font-size: 32px; margin: 0;">🔍 Resume Analysis</h1>
        <p style="color: #6B7280; font-size: 18px;">Target: <strong>{selected_job}</strong></p>
    </div>
    
    <!-- Score Card -->
    <div style="background: linear-gradient(135deg, {color}22, {color}44); border: 3px solid {color}; border-radius: 20px; padding: 30px; text-align: center; margin-bottom: 25px;">
        <h2 style="color: {color}; font-size: 48px; margin: 0;">{match_score}%</h2>
        <p style="color: #374151; font-size: 20px; margin: 10px 0 0 0;">{emoji} Match Score</p>
    </div>
    
    <!-- Stats Row -->
    <div style="display: flex; gap: 20px; margin-bottom: 25px;">
        <div style="flex: 1; background: #22c55e22; border: 2px solid #22c55e; border-radius: 15px; padding: 20px; text-align: center;">
            <h3 style="color: #22c55e; font-size: 28px; margin: 0;">{matched_count}</h3>
            <p style="color: #374151; margin: 5px 0 0 0;">✅ Skills You Have</p>
        </div>
        <div style="flex: 1; background: #f59e0b22; border: 2px solid #f59e0b; border-radius: 15px; padding: 20px; text-align: center;">
            <h3 style="color: #f59e0b; font-size: 28px; margin: 0;">{missing_count}</h3>
            <p style="color: #374151; margin: 5px 0 0 0;">📝 Skills to Improve</p>
        </div>
    </div>
    
    <!-- Skills You Have -->
    <div style="background: #22c55e11; border-left: 5px solid #22c55e; border-radius: 10px; padding: 20px; margin-bottom: 20px;">
        <h3 style="color: #22c55e; font-size: 22px; margin: 0 0 15px 0;">✅ Skills You Have ({matched_count})</h3>
        <div style="display: flex; flex-wrap: wrap; gap: 10px;">
            {"".join([f'<span style="background: #22c55e33; color: #166534; padding: 8px 16px; border-radius: 20px; font-size: 14px;">{s.title()}</span>' for s in present_skills]) if present_skills else '<span style="color: #6B7280;">No matching skills detected</span>'}
        </div>
    </div>
    
    <!-- Skills to Improve -->
    <div style="background: #f59e0b11; border-left: 5px solid #f59e0b; border-radius: 10px; padding: 20px; margin-bottom: 20px;">
        <h3 style="color: #f59e0b; font-size: 22px; margin: 0 0 15px 0;">📝 Skills to Improve ({missing_count})</h3>
        <div style="display: flex; flex-wrap: wrap; gap: 10px;">
            {"".join([f'<span style="background: #f59e0b33; color: #92400e; padding: 8px 16px; border-radius: 20px; font-size: 14px;">{s.title()}</span>' for s in missing_skills]) if missing_skills else '<span style="color: #22c55e; font-size: 18px;">🎉 Great! You have all required skills!</span>'}
        </div>
    </div>
    
    <!-- Required Skills -->
    <div style="background: #4F46E511; border-left: 5px solid #4F46E5; border-radius: 10px; padding: 20px;">
        <h3 style="color: #4F46E5; font-size: 22px; margin: 0 0 15px 0;">📋 All Required Skills</h3>
        <div style="display: flex; flex-wrap: wrap; gap: 10px;">
            {''.join([f'<span style="background: #4F46E533; color: #3730a3; padding: 8px 16px; border-radius: 20px; font-size: 14px;">{s.title()}</span>' for s in job_skills.split(',')])}
        </div>
    </div>
    
</div>
"""
    
    return result

# ================================
# GRADIO INTERFACE
# ================================

custom_css = """
body {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    min-height: 100vh;
}
.main-container {
    background: rgba(255, 255, 255, 0.95);
    border-radius: 30px;
    padding: 40px;
    box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
    margin: 20px;
}
.title {
    font-size: 42px !important;
    font-weight: 800 !important;
    background: linear-gradient(90deg, #667eea, #764ba2, #f59e0b);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 10px !important;
}
.subtitle {
    text-align: center;
    color: #6B7280;
    font-size: 18px;
    margin-bottom: 30px !important;
}
.input-label {
    font-size: 18px !important;
    font-weight: 600 !important;
    color: #374151 !important;
    margin-bottom: 10px !important;
}
.job-dropdown {
    border-radius: 15px !important;
    border: 2px solid #667eea !important;
}
.analyze-btn {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    border: none !important;
    color: white !important;
    font-size: 20px !important;
    font-weight: 700 !important;
    padding: 15px 40px !important;
    border-radius: 25px !important;
    box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4) !important;
    transition: all 0.3s ease !important;
}
.analyze-btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6) !important;
}
.results-section {
    background: white;
    border-radius: 20px;
    padding: 30px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
    margin-top: 30px;
}
"""

with gr.Blocks(css=custom_css, title="AI Resume Analyzer") as demo:
    
    gr.Markdown("""
    <div class="main-container">
        <h1 class="title">🤖 AI Resume Analyzer</h1>
        <p class="subtitle">Upload your resume and discover your job match score!</p>
    </div>
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 🎯 Select Job Role")
            job_dropdown = gr.Dropdown(
                choices=job_roles, 
                label="",
                value=job_roles[0] if job_roles else None,
                container=False
            )
        
        with gr.Column(scale=1):
            gr.Markdown("### 📄 Upload Resume")
            file_input = gr.File(
                label="",
                file_types=[".pdf"],
                container=False
            )
    
    with gr.Row():
        gr.Button("🔍 Analyze My Resume", variant="primary", size="lg").click(
            fn=analyze_resume,
            inputs=[file_input, job_dropdown],
            outputs=gr.HTML()
        )
    
    with gr.Row():
        output_result = gr.HTML("""
        <div style="text-align: center; padding: 60px; background: white; border-radius: 20px; margin-top: 30px;">
            <p style="font-size: 24px; color: #6B7280;">📤 Upload your resume and click analyze to see results</p>
        </div>
        """)

if __name__ == "__main__":
    demo.launch(share=False)

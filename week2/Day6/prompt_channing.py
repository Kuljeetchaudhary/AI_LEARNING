import os
import re
import time
from dotenv import load_dotenv
from pydantic import BaseModel
from groq import Groq

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")
model = os.getenv("MODEL")

if not my_api_key:
    raise ValueError("API key is not found")

client = Groq(api_key = my_api_key)


JD = """
# Job Description: Junior AI Engineer

**Company:** TechNova AI Solutions  
**Position:** Junior AI Engineer  
**Experience:** Fresher / 0–1 Year  
**Employment Type:** Full-Time  
**Location:** Noida, India

### About the Role
We are looking for a motivated Junior AI Engineer interested in Artificial Intelligence, Machine Learning, and Generative AI. The candidate will work with the development team to build AI-powered applications and intelligent automation systems.

### Responsibilities
1. Develop and test AI and Machine Learning applications.
2. Work with Python libraries such as NumPy, Pandas, and Scikit-learn.
3. Build LLM-powered applications using APIs.
4. Work with LangChain and prompt engineering.
5. Process and analyze structured and unstructured data.
6. Understand REST APIs and backend integration.
7. Collaborate with developers to build AI-based solutions.

### Required Skills
- Python programming.
- Basic knowledge of Machine Learning.
- Understanding of Generative AI and LLMs.
- Prompt Engineering.
- REST API integration.
- NumPy and Pandas.
- Basic SQL and MongoDB.
- Git and GitHub.

### Preferred Skills
- LangChain.
- RAG (Retrieval-Augmented Generation).
- Vector databases such as Qdrant or Pinecone.
- FastAPI or Flask.
- Docker fundamentals.

### Educational Qualification
B.Tech / B.E. in Computer Science, IT, AI, Data Science, or equivalent.

### Selection Criteria
Candidates will be evaluated based on technical skills, practical projects, problem-solving ability, and willingness to learn.
"""

Candidate_resume = """
# Priya Singh
Email: priya.singh@example.com  
Phone: 9812345678

### Career Objective
Data Analyst with an interest in data science and machine learning.

### Education
B.Tech Computer Science – 2024

### Technical Skills
- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- SQL, Excel
- Power BI
- Statistics
- Basic Machine Learning
- Data Cleaning and Visualization

### Projects
1. **Sales Data Analysis:** Analyzed sales data using Python and Power BI.
2. **Customer Segmentation:** Applied clustering algorithms to customer datasets.
3. **House Price Prediction:** Developed a basic regression model using Scikit-learn.

### Internship
Data Analyst Intern – DataWorks (4 Months)

### Certifications
- Data Analytics
- Python for Data Analysis
"""

def ask_LLM(system_prompt , user_prompt):
    system_message = {
        "role":"system",
        "content":system_prompt
    }
    user_message = {
        "role":"user",
        "content":user_prompt
    }
    messages = [system_message,user_message]

    response = client.chat.completions.create(model=model,messages=messages,temperature=0)
    answer = response.choices[0].message.content

    return answer


def read_Job_description(JD):
    print("STEP 1 WORKING")
    system_prompt = """
       you are an expert HR in a MNC you hires candidtes for your company all around the world in various openings 
       today ,you are appointed as a pannel member to appoint the candidates that are best fits for the job opening inyour company you are provided a JD and candidates resumes provided by the the adminstrative of the company
       """
    user_prompt = f"""
       here is the  JOB decription  that ar directly comes from the higher authorities of the company 
       {JD} read the JD carefully
       """
    return ask_LLM(system_prompt,user_prompt)

def read_Candidate_resume(Candidate_resume):
    print("STEP 2 WORKING")
    system_prompt = """
      you are an expert HR in a MNC you hires candidtes for your company all around the world in various openings 
      today you are appointed as a pannel member to appoint the candidates that are best fits for the job opening in your company based on the JD
      """
    user_prompt = f"""
      here is the Resume of that ar candidate who applied in  your company opening.
      {Candidate_resume} read the resume carefully
      """
    return ask_LLM(system_prompt,user_prompt)

def matched_profile(Candidate_resume,JD):
    print("STEP 3 WORKING")
    system_prompt = f"""
      you have to analyse the JD {JD} and resume {Candidate_resume} evaluate the outcome
      """
    user_prompt = """
      
      i want clear and conform outcome like what skills does candiates have matched based on JD and an overfall fit percentage of candidate resume out of score 100
      OUTPUT FORMAT:
      1. first write all JD skills  dont ruin the JD and all dont menttion extra  skills other than mentioned in JD
      2. secondly  mesntion the candidates skills  from the resume and then predict the final output and score whather the candidates is fit for the job position or not 
      """
    return ask_LLM(system_prompt,user_prompt)


JD_resolve = read_Job_description(JD)
Resume_resolever =  read_Candidate_resume(Candidate_resume)
final_output = matched_profile(Candidate_resume,JD)

print(JD_resolve)
time.sleep(5)
print(Resume_resolever)
time.sleep(5)
print(final_output)
time.sleep(5)



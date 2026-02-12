import os
import io
import datetime
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Request, Depends, HTTPException, status
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
import google.generativeai as genai
from dotenv import load_dotenv
from PIL import Image

# Auth & DB Imports
from sqlalchemy import create_engine, Column, Integer, String
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from pydantic import BaseModel
from passlib.context import CryptContext
from jose import JWTError, jwt

# Load environment variables
load_dotenv()

# --- DATABASE SETUP ---
SQLALCHEMY_DATABASE_URL = "sqlite:///./users.db"
engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class UserDB(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True)
    email = Column(String, unique=True, index=True)
    hashed_password = Column(String)

Base.metadata.create_all(bind=engine)

# --- SECURITY CONSTANTS ---
SECRET_KEY = "gizli_anahtar_buraya_gelecek_random_string_olmali" # In prod, use env var
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

pwd_context = CryptContext(schemes=["pbkdf2_sha256"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

# --- Pydantic Models ---
class UserCreate(BaseModel):
    username: str
    email: str
    password: str

class Token(BaseModel):
    access_token: str
    token_type: str

# --- Dependency ---
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# --- Auth Helpers ---
def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password):
    return pwd_context.hash(password)

def create_access_token(data: dict, expires_delta: Optional[datetime.timedelta] = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.datetime.utcnow() + expires_delta
    else:
        expire = datetime.datetime.utcnow() + datetime.timedelta(minutes=15)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

async def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception
    user = db.query(UserDB).filter(UserDB.username == username).first()
    if user is None:
        raise credentials_exception
    return user

app = FastAPI()

# --- CORS Middleware (FlutterFlow Erişimi İçin) ---
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Production'da spesifik domainler girilmeli
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Setup Templates
templates = Jinja2Templates(directory="templates")

# Configure Google Gemini
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if GOOGLE_API_KEY:
    print(f"API Key Loaded: {GOOGLE_API_KEY[:5]}...{GOOGLE_API_KEY[-5:]}")
    genai.configure(api_key=GOOGLE_API_KEY)
else:
    print("API Key NOT Found!")

# --- AUTH ENDPOINTS ---

@app.post("/register", response_model=Token)
def register(user: UserCreate, db: Session = Depends(get_db)):
    try:
        print(f"DEBUG: Register Request for {user.username}, {user.email}")
        db_user = db.query(UserDB).filter(UserDB.username == user.username).first()
        if db_user:
            print("DEBUG: Username already registered")
            raise HTTPException(status_code=400, detail="Username already registered")
        
        hashed_password = get_password_hash(user.password)
        new_user = UserDB(username=user.username, email=user.email, hashed_password=hashed_password)
        db.add(new_user)
        db.commit()
        db.refresh(new_user)
        print("DEBUG: User created successfully")
        
        access_token_expires = datetime.timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
        access_token = create_access_token(
            data={"sub": new_user.username}, expires_delta=access_token_expires
        )
        return {"access_token": access_token, "token_type": "bearer"}
    except Exception as e:
        print(f"CRITICAL ERROR in /register: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

@app.post("/token", response_model=Token)
async def login_for_access_token(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    print(f"DEBUG: Login Request for {form_data.username}")
    user = db.query(UserDB).filter(UserDB.username == form_data.username).first()
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token_expires = datetime.timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user.username}, expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer"}

@app.get("/users/me")
async def read_users_me(current_user: UserDB = Depends(get_current_user)):
    return {"username": current_user.username, "email": current_user.email}


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

import tempfile

@app.post("/analyze")
async def analyze_coffee(file: UploadFile = File(...), audio: Optional[UploadFile] = File(None)):
    if not GOOGLE_API_KEY:
        return JSONResponse(
            content={"error": "API Key eksik. Lütfen GOOGLE_API_KEY çevre değişkenini ayarlayın."},
            status_code=500
        )

    temp_audio_path = None
    try:
        # Read image file
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Initialize Model
        model = genai.GenerativeModel('gemini-flash-latest')

        inputs = [image]
        
        # Audio Processing
        audio_prompt_part = ""
        if audio:
             try:
                # Save audio to temp file
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
                    tmp.write(await audio.read())
                    temp_audio_path = tmp.name
                
                # Upload to Gemini (Multimodal)
                audio_file = genai.upload_file(path=temp_audio_path)
                inputs.append(audio_file)
                audio_prompt_part = """
                AYRICA SANA BİR SES KAYDI GÖNDERİYORUM.
                Bu sesi dinle ve kullanıcının duygu durumunu (stresli, neşeli, üzgün, heyecanlı vb.) analiz et.
                Yorumunu yaparken bu duygu durumunu dikkate al.
                Eğer kullanıcı üzgünse teselli verici, neşeliyse coşkulu konuş.
                Yanıtının sonuna mutlaka JSON formatında şunu ekle:
                ```json
                {"audio_energy": "Yüksek/Düşük/Orta", "emotion": "Tespit Edilen Duygu"}
                ```
                """
             except Exception as audio_err:
                 print(f"Audio Error: {audio_err}")
                 # Continue without audio if fails

        # Prompt
        base_prompt = """ÖNCE FOTOĞRAFI ANALİZ ET:
        Bu fotoğrafta bir Türk kahvesi fincanı, tabağı veya  telvesi var mı?
        Eğer YOKSA, sadece ve sadece şu kelimeyi yaz: "INVALID_IMAGE"
        
        Eğer VARSA, derinlemesine analiz et ve şu kurallara göre fal bak:
        1. Her paragrafın başında **BAŞLIK** şeklinde (iki yıldız arasında) konu başlığını yaz. Bu başlıklar BÜYÜK HARFLERLE olsun.
        2. Bolca mistik emoji kullan (🔮, ✨, 🌙, ☕, 👁️, ⚡ vb.).
        3. Dilin BURÇ YORUMU gibi değil, KADİM BİR KAHİN gibi olsun. Çok gizemli, şiirsel, merak uyandırıcı ve iddialı cümleler kur.
        4. "Kariyer Yolu", "Aşkın Sırrı", "Geleceğin Gölgeleri" gibi dramatik başlıklar seç.
        5. Yanıtı dümdüz verme, okuyucuyu içine çek.
        """
        
        final_prompt = base_prompt + audio_prompt_part
        inputs.insert(0, final_prompt)

        # Generate content
        response = model.generate_content(inputs)
        response_text = response.text.strip()

        if "INVALID_IMAGE" in response_text:
             return JSONResponse(
                content={"error": "Bu görselde bir kahve fincanı göremiyorum. Lütfen net bir kahve falı fotoğrafı yükle. 🔮"},
                status_code=400
            )
        
        return JSONResponse(content={"fortune": response_text})

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(content={"error": str(e)}, status_code=500)
    finally:
        # Cleanup temp file
        if temp_audio_path and os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

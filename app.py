from pathlib import Path
import os
from datetime import datetime, timedelta

from flask import ( Flask,
                    render_template,
                    request,
                    redirect,
                    url_for,
                    session,
                    flash,)

from werkzeug.utils import secure_filename
from werkzeug.security import check_password_hash

from prediction import PredictPlate
from database import CarParkDB

BaseDir = Path(__file__).resolve().parent
UploadDir = BaseDir / "uploads"
UploadDir.mkdir(exist_ok=True)
AllowedExtensions = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

IdleLimit = timedelta(minutes=10)

app = Flask(__name__)
app.secret_key = "super-secret-key"
Username = "admin"
Password_hash = "pbkdf2:sha256:1000000$mozSeLmAFHPr9Dp3$2f356340a657a8f0b911428b9953af055efee2038671f4590961c13d5b8a78fd"
#Parking@Godalming = password

db = CarParkDB(str(BaseDir / "ANPR.db"))

def _normalise(plate):
    return plate.replace(" ", "").upper()

@app.before_request
def enforce_idle_timeout():
    if session.get("logged_in"):
        last = session.get("last_active")
        if last and datetime.now() - datetime.fromisoformat(last) > IdleLimit:
            session.clear()
            flash("You were logged out due to inactivity.")
            return redirect(url_for("login"))
        session["last_active"] = datetime.now().isoformat()

@app.template_filter("format_plate")
def format_plate(plate):
    plate = plate or ""
    if len(plate) == 7:            #Standard UK plate: AB12 CDE
        return plate[:4] + " " + plate[4:]
    return plate                   #Leave odd-length reads untouched

@app.template_filter("format_time")
def format_time(value):
    if not value:
        return ""
    try:
        dt = datetime.fromisoformat(value)
    except (ValueError, TypeError):
        return value                      #If it's not a date, leave it alone
    return dt.strftime("%d/%m/%Y, %H:%M")  #Looks like: 22/06/2026, 17:30

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        if username == Username and check_password_hash(Password_hash, password):
            session["logged_in"] = True
            return redirect(url_for("index"))
        flash("Incorrect username or password.")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.")
    return redirect(url_for("login"))


@app.route("/")
def index():
    if not session.get("logged_in"):
        return redirect(url_for("login"))
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if not session.get("logged_in"):
        return redirect(url_for("login"))
    file = request.files.get("image")
    if not file or file.filename == "":
        flash("Please choose an image first.")
        return redirect(url_for("index"))
    
    ext = Path(file.filename).suffix.lower()
    if ext not in AllowedExtensions:
        flash(f"Unsupported file type '{ext}'. Use a PNG or a JPEG.")
        return redirect(url_for("index"))
    
    save_path = UploadDir / secure_filename(file.filename)
    file.save(save_path)

    try:
        plate, confidences = PredictPlate(save_path)
    except Exception:
        flash("That image couldn't be processed. Please upload a clear photo of a number plate.")
        return redirect(url_for("index"))

    if not plate:
        flash("No characters could be read. Make sure it's just an image of a plate and try again.")
        return redirect(url_for("index"))
    
    Threshold = 0.5
    low = [
        f"position {i+1} ({char}, confidence: {conf:.0%})"
        for i, (char, conf) in enumerate(confidences)
        if conf < Threshold
    ]
    if low:
        flash("Low confidence on " + ", ".join(low) + " - the reading may be wrong, consider retaking the photo.")

    os.remove(save_path)

    db.add_upload_action(plate)

    return redirect(url_for("result", plate=plate))

@app.route("/result")
def result():
    if not session.get("logged_in"):
        return redirect(url_for("login"))
    plate = _normalise(request.args.get("plate", ""))
    if not plate:
        return redirect(url_for("index"))
    return render_template("result.html", plate=plate, is_banned=db.is_banned(plate))

@app.route("/details/<plate>")
def details(plate):
    if not session.get("logged_in"):
        return redirect(url_for("login"))
    plate = _normalise(plate)
    record = db.get_details(plate)
    if not record:
        flash(f"No record found for plate '{plate}'.")
        return redirect(url_for("index"))
    return render_template("details.html", plate=plate, record=record, history=db.get_vehicle_history(plate))

@app.route("/ban/<plate>", methods=["GET", "POST"])
def ban(plate):
    if not session.get("logged_in"):
        return redirect(url_for("login"))
    
    plate = _normalise(plate)
    record = db.get_details(plate)
    #"known" = system already has this student's name and ID from a previous ban
    known = bool(record and record["student_first_name"] and record["student_last_name"] and record["student_id"])

    if request.method == "GET":
        return render_template("ban.html", plate=plate, record=record, known=known)

    reason = request.form.get("reason", "").strip()

    if known:
        if not reason:
            flash("A reason is required to ban a vehicle.")
            return redirect(url_for("ban", plate=plate))
        db.ban(plate, reason, record["student_first_name"], record["student_last_name"], record["student_id"])            #ON CONFLICT keeps the existing name/ID
    else:
        student_first_name = request.form.get("student_first_name", "").strip()
        student_last_name = request.form.get("student_last_name", "").strip()
        student_id = int(request.form.get("student_id", "").strip())
        if not reason or not student_first_name or not student_last_name or not student_id:
            flash("All fields are required to ban a vehicle.")
            return redirect(url_for("ban", plate=plate))
        db.ban(plate, reason, student_first_name, student_last_name, student_id)

    flash(f"{plate} has been banned.")
    return redirect(url_for("details", plate=plate))

@app.route("/unban/<plate>", methods=["POST"])
def unban(plate):
    if not session.get("logged_in"):
        return redirect(url_for("login"))
    
    plate = _normalise(plate)
    if not db.get_details(plate):
        flash(f"No record found for plate '{plate}'.")
        return redirect(url_for("index"))
    db.unban(plate)
    flash(f"{plate} has been unbanned.")
    return redirect(url_for("details", plate=plate))

@app.route("/history")
def history():
    if not session.get("logged_in"):
        return redirect(url_for("login"))
    
    return render_template("history.html", events=db.recent_events(limit=50))


@app.route("/vehicles")
def vehicles():   
    if not session.get("logged_in"):
        return redirect(url_for("login")) 
    
    return render_template("vehicles.html", vehicle=db.get_vehicle_details())

@app.route("/add_vehicle", methods=["GET", "POST"])
def add_vehicle():
    if not session.get("logged_in"):
        return redirect(url_for("login"))
    
    if request.method == "GET":
        return render_template("add_vehicle.html")

    plate = request.form.get("plate", "").strip()
    student_first_name = request.form.get("student_first_name", "").strip()
    student_last_name = request.form.get("student_last_name", "").strip()
    student_id = int(request.form.get("student_id", "").strip())

    if not plate or not student_first_name or not student_last_name or not student_id:
        flash("All fields are required to add a vehicle.")
        return redirect(url_for("add_vehicle"))

    plate = _normalise(plate)
    record = db.get_details(plate)
    known = bool(record and record["plate"] and record["student_first_name"] and record["student_last_name"] and record["student_id"])

    if known:
        flash(f"Vehicle with plate '{plate}' already exists in the system.")
        return redirect(url_for("vehicles"))

    db.add_vehicle(plate,  student_id, student_first_name, student_last_name)
    flash(f"Vehicle added: {plate}")
    return redirect(url_for("vehicles"))


if __name__ == "__main__":
    app.run(debug=True, port=8000)

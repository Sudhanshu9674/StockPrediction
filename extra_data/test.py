import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase # Used for attachments
from email import encoders # Used for encoding attachments
import os # Used for file path operations

def send_email_with_pdf(subject, receiver_email, pdf_filename):
    """
    Sends an email with a PDF attachment using Gmail's SMTP server.

    Args:
        subject (str): The subject line of the email.
        receiver_email (str): The recipient's email address.
        pdf_filename (str): The full path to the PDF file to be attached.
    """
    sender_email = "anar.rustamov0001@gmail.com"
    message_body = "Hello, this is an email with a PDF attachment."

    # Fetch password from environment variable for better security
    smtp_password = os.environ.get("SMTP_PASSWORD")

    # Debugging print statement to show the value of the environment variable
    print(f"DEBUG: Value of SMTP_PASSWORD from environment: '{smtp_password}'")

    if not smtp_password:
        print("Error: SMTP_PASSWORD environment variable not set.")
        print("Please set the SMTP_PASSWORD environment variable with your App Password.")
        return # Exit the function if password is not found

    # Create the email message
    msg = MIMEMultipart()
    msg["From"] = sender_email
    msg["To"] = receiver_email
    msg["Subject"] = subject
    msg["Bcc"] = receiver_email # Added for consistency with previous code
    msg.attach(MIMEText(message_body, "plain"))

    # Attach the PDF file
    if not os.path.exists(pdf_filename):
        print(f"Error: The file '{pdf_filename}' was not found.")
        return # Use return instead of exit(1) for better integration in larger scripts

    try:
        with open(pdf_filename, "rb") as pdf_file:
            base_pdf_filename = os.path.basename(pdf_filename)
            # Using MIMEBase for consistency with the previous immersive
            pdf_attachment = MIMEBase("application", "octet-stream")
            pdf_attachment.set_payload(pdf_file.read())
            encoders.encode_base64(pdf_attachment) # Encode the attachment
            pdf_attachment.add_header("Content-Disposition", f"attachment; filename= {base_pdf_filename}")
            msg.attach(pdf_attachment)
        print(f"Attached file: {base_pdf_filename}")
    except Exception as e:
        print(f"Error attaching file {pdf_filename}: {e}")
        return # Use return instead of exit(1)

    # Gmail SMTP server configuration
    smtp_server = "smtp.gmail.com"
    smtp_port = 587  # Port 587 for TLS

    # Connect to the SMTP server and send the email
    try:
        with smtplib.SMTP(smtp_server, smtp_port) as server:
            server.starttls()  # Enable TLS
            server.login(sender_email, smtp_password)  # Login to your Gmail account
            server.sendmail(sender_email, receiver_email, msg.as_string())
        print("Email sent successfully!")
    except smtplib.SMTPAuthenticationError:
        print("Error: SMTP Authentication Failed.")
        print("Please ensure your App Password is correct and 2-Step Verification is enabled for your Gmail account.")
        print("Also, verify that the 'SMTP_PASSWORD' environment variable is set correctly.")
    except smtplib.SMTPException as e:
        print(f"Error sending email: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    # Example usage:
    # Before running, set the environment variable:
    # On Windows: set SMTP_PASSWORD=your_app_password
    # On macOS/Linux: export SMTP_PASSWORD=your_app_password
    test_subject = "Updated Test Email with PDF (Env Var Password)"
    test_receiver = "anar.rustamov0001@gmail.com"
    test_pdf_path = "C:/Users/mourn/PycharmProjects/DataScienceLearning/stockdata/pdf_gen/Predictions_12_Months_May_20.pdf"

    send_email_with_pdf(test_subject, test_receiver, test_pdf_path)

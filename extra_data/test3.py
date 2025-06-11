import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase  # Import for attachments
from email import encoders  # Import for encoding attachments
import os  # Import for handling file paths


def send_gmail(sender_email, app_password, receiver_email, subject, body, file_path=None):
    """
    Sends an email using Gmail's SMTP server, with an optional file attachment.

    Args:
        sender_email (str): Your Gmail address.
        app_password (str): The App Password generated from your Google Account security settings.
                            (NOT your regular Gmail password)
        receiver_email (str): The recipient's email address.
        subject (str): The subject line of the email.
        body (str): The plain text body of the email.
        file_path (str, optional): The full path to the file to be attached. Defaults to None.
    """
    try:
        # Create a multipart message and set headers
        message = MIMEMultipart()
        message["From"] = sender_email
        message["To"] = receiver_email
        message["Subject"] = subject
        message["Bcc"] = receiver_email  # For sending to yourself

        # Add body to email
        message.attach(MIMEText(body, "plain"))

        # Add attachment if file_path is provided
        if file_path:
            if not os.path.exists(file_path):
                print(f"Error: Attachment file not found at {file_path}")
                return

            try:
                with open(file_path, "rb") as attachment:
                    # Add file as application/octet-stream
                    # Email client can usually download this automatically as attachment
                    part = MIMEBase("application", "octet-stream")
                    part.set_payload(attachment.read())

                # Encode file in base64
                encoders.encode_base64(part)

                # Add header as key/value pair to attachment part
                part.add_header(
                    "Content-Disposition",
                    f"attachment; filename= {os.path.basename(file_path)}",
                )

                # Add attachment to message
                message.attach(part)
                print(f"Attached file: {os.path.basename(file_path)}")

            except Exception as e:
                print(f"Error attaching file {file_path}: {e}")
                return  # Exit function if attachment fails

        # Connect to Gmail's SMTP server
        # The default port for TLS is 587
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()  # Upgrade the connection to a secure encrypted SSL/TLS connection
        server.login(sender_email, app_password)  # Login to the email account

        # Send the email
        server.sendmail(sender_email, receiver_email, message.as_string())
        print(f"Email sent successfully to {receiver_email}!")

    except smtplib.SMTPAuthenticationError:
        print("Error: SMTP Authentication Failed.")
        print("This usually means your username or password (or App Password) is incorrect,")
        print("or you haven't enabled 'App passwords' for your Gmail account.")
        print("Please check your Google Account security settings.")
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        if 'server' in locals() and server:
            server.quit()  # Close the SMTP connection


if __name__ == "__main__":
    # --- Configuration ---
    # Replace with your actual Gmail address
    my_email = "anar.rustamov0001@gmail.com"
    # IMPORTANT: Replace with your generated App Password (NOT your regular password)
    # See instructions above on how to generate an App Password.
    my_app_password = "jnrd dnyo aorm zmss"  # <<<--- UPDATED!

    # The recipient email (sending to yourself in this case)
    recipient_email = "anar.rustamov0001@gmail.com"

    # Email content
    email_subject = "Test Email from Python Script with Attachment"
    email_body = "Hello Anar,\n\nThis is a test email sent from a Python script with an attached PDF.\n\nBest regards,\nYour Python Script"

    # Path to the file you want to attach
    attachment_path = "C:/Users/mourn/PycharmProjects/DataScienceLearning/stockdata/pdf_gen/Predictions_12_Months_May_20.pdf"

    # Call the function to send the email with the attachment
    send_gmail(my_email, my_app_password, recipient_email, email_subject, email_body, attachment_path)

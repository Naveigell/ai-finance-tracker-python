import os
import traceback
from pathlib import Path

from dotenv import load_dotenv
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

from utils.file import File

load_dotenv()


SCOPES = ["https://www.googleapis.com/auth/drive.file"]

TOKEN_PATH = "credentials/token.json"


class GoogleDrive(File):

    def __init__(self, folder_name: str=None):
        super().__init__()

        self.creds = None
        self.files_to_upload = []
        self.folder_name = folder_name

    def setup(self):
        if os.path.exists(TOKEN_PATH):
            self.creds = Credentials.from_authorized_user_file(
                TOKEN_PATH,
                SCOPES
            )

        if not self.creds or not self.creds.valid:
            if self.creds and self.creds.expired and self.creds.refresh_token:
                self.creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(
                    os.getenv("GOOGLE_DROVE_OAUTH_PATH", './credentials/oauth-google-drive-finance-tracker-ai.json'),
                    SCOPES
                )

                self.creds = flow.run_local_server(port=0)

            with open(TOKEN_PATH, "w") as token:
                token.write(self.creds.to_json())

    def add_files(self, files):

        if not isinstance(files, list):
            files = [files]

        for file in files:
            if not os.path.exists(file):
                raise FileNotFoundError(f"File {file} not found")

            self.files_to_upload.append(file)

    def upload(self):

        print(f"\n\nUploading files ...")

        if not self.creds:
            raise ValueError("Credentials not found")

        if not self.files_to_upload:
            raise ValueError("No files to upload")

        service = build(
            "drive",
            "v3",
            credentials=self.creds
        )

        for file_path in self.files_to_upload:
            try:
                file = Path(file_path)
                filename = file.name

                file_metadata = {
                    "name": filename,
                }

                if self.folder_name is not None:

                    parent_id = self.get_folder_id(
                        service,
                        self.folder_name,
                    )

                    file_metadata = {
                        "name": file.name,
                        "parents": [parent_id],
                    }

                media = MediaFileUpload(
                    file_path,
                    mimetype="application/json"
                )

                file = service.files().create(
                    body=file_metadata,
                    media_body=media,
                    fields="id, name, webViewLink"
                ).execute()

                permission = {
                    "type": "anyone",
                    "role": "reader"
                }

                service.permissions().create(
                    fileId=file["id"],
                    body=permission
                ).execute()

                print(f"Uploaded '{filename}' in '{file_path}' path")
            except Exception as error:
                tb = error.__traceback__
                line_number = traceback.extract_tb(tb)[-1].lineno

                print(f"Failed to upload {file_path} : {error}")
                print(f"Error type: {type(error).__name__}")
                print(f"Occurred on line: {line_number}")

                continue

    def get_folder_id(self, service, folder_name, create_if_not_found=True):

        query = (
            f"name = '{folder_name}' "
            "and mimeType = 'application/vnd.google-apps.folder' "
            "and trashed = false"
        )

        results = service.files().list(
            q=query,
            spaces="drive",
            fields="files(id, name)"
        ).execute()

        folders = results.get("files", [])

        if folders:
            return folders[0]["id"]

        if not create_if_not_found:
            raise FileNotFoundError(f"Folder '{folder_name}' not found")

        folder_metadata = {
            "name": folder_name,
            "mimeType": "application/vnd.google-apps.folder"
        }

        folder = service.files().create(
            body=folder_metadata,
            fields="id, name"
        ).execute()

        return folder["id"]
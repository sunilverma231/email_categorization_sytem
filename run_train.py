import yaml
from src.models.train import train_model

config = yaml.safe_load(open("src/config/config.yaml"))

train_model(
	"data/train_emails.csv",
	config
)

FROM hiyouga/llamafactory:latest
COPY wheels /tmp/e2e_wheels
RUN python -m pip install --no-index --find-links=/tmp/e2e_wheels numpy==1.26.4 pandas==2.2.2 pdfplumber==0.11.9 pypdf==6.6.0 openpyxl==3.1.5 rapidfuzz==3.14.3 pyscipopt==6.1.0 graphviz==0.20.3 pytest==8.4.1 pytest-json-ctrf==0.3.5 && rm -rf /tmp/e2e_wheels
RUN mkdir -p /app/output /root /skills /logs/verifier
WORKDIR /app
ENTRYPOINT []
CMD ["sleep", "infinity"]

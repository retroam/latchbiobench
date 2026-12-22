FROM --platform=linux/amd64 public.ecr.aws/p5z7v3z8/ddf842/4c40e22618:rdb_agent_v1-152384b3

RUN mkdir -p /workspace/data /var/lib/multistep /etc/multistep
COPY submit_answer.py /usr/local/bin/submit_answer
RUN chmod +x /usr/local/bin/submit_answer
WORKDIR /workspace

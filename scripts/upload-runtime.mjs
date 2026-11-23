import { spawnSync } from 'node:child_process';

const keys = ['OPENAI_API_KEY', 'LAB_AI_PROVIDER', 'LAB_AI_BASE_URL', 'LAB_AI_CHAT_MODEL', 'LAB_AI_EMBED_MODEL', 'LAB_AI_TEMPERATURE', 'LAB_AI_SERVICE_TOKEN'];
const config = Object.fromEntries(keys.map(key => [key, process.env[key] || '']));
for (const key of keys.filter(key => !['LAB_AI_TEMPERATURE'].includes(key))) {
  if (!config[key]) throw new Error(`Missing GitHub secret: ${key}`);
}
const result = spawnSync('ssh', ['-i', process.env.DEPLOY_KEY_FILE, '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', `UserKnownHostsFile=${process.env.DEPLOY_HOSTS_FILE}`, process.env.DEPLOY_SSH_TARGET, 'upload-runtime'], {
  input: JSON.stringify(config), encoding: 'utf8', timeout: 30000,
});
// Never echo captured remote output: it could contain credentials.
if (result.error || result.status !== 0) throw new Error('Runtime configuration upload failed');
console.log('Runtime configuration uploaded');

name: US Stocks Single-Leg Options Agent (Every Day | $5k Cap)

on:
  schedule:
    # Mon-Fri (1-5) backup triggers covering both EDT (13:32-20:02 UTC) and EST (14:32-21:02 UTC)
    - cron: '32 13 * * 1-5'
    - cron: '2,32 14-20 * * 1-5'
  workflow_dispatch:
    inputs:
      test_mode:
        description: 'Force single stock options test scan and send Telegram report now'
        required: false
        default: 'false'
        type: boolean
      chain_next:
        description: 'Automatically trigger next 15m burst during Mon-Fri US market hours'
        required: false
        default: 'true'
        type: boolean

permissions:
  contents: write
  actions: write

jobs:
  run-zero-dte-stocks:
    runs-on: ubuntu-latest
    timeout-minutes: 20
    concurrency:
      group: zero-dte-stock-agent-chain
      cancel-in-progress: false

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4

      - name: Set up Python 3.11
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: 'pip'

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt

      - name: Run Single-Leg Stock Options 15m Burst
        env:
          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
          TELEGRAM_BOT_TOKEN: ${{ secrets.TELEGRAM_BOT_TOKEN }}
          TELEGRAM_CHAT_ID: ${{ secrets.TELEGRAM_CHAT_ID }}
        run: |
          if [ "${{ github.event.inputs.test_mode }}" == "true" ]; then
            python -u zero_dte_options_agent.py --test
          else
            python -u zero_dte_options_agent.py --burst-minutes 15
          fi

      - name: Commit updated zero_dte_trades.db safely
        if: always()
        run: |
          git config --local user.email "github-actions[bot]@users.noreply.github.com"
          git config --local user.name "github-actions[bot]"
          git add zero_dte_trades.db
          if ! git diff --staged --quiet; then
            git commit -m "chore: update zero_dte_trades.db [skip ci]"
            for i in 1 2 3; do
              git pull --rebase origin "${{ github.ref_name }}" && git push && break
              echo "Push conflict on zero_dte_trades.db, retrying ($i/3)..."
              sleep 3
            done
          else
            echo "No changes to zero_dte_trades.db."
          fi

      - name: Chain next 15m burst every weekday if US market is open
        if: always() && github.event.inputs.test_mode != 'true' && github.event.inputs.chain_next != 'false'
        env:
          GH_TOKEN: ${{ secrets.GH_WORKFLOW_PAT || github.token }}
        run: |
          NY_DAY=$(TZ="America/New_York" date +%u)
          NY_HHMM=$(TZ="America/New_York" date +%H%M)
          WORKFLOW_FILE=$(basename "${GITHUB_WORKFLOW_REF%%@*}")
          echo "NY Day: $NY_DAY | Time: $NY_HHMM | Workflow: $WORKFLOW_FILE"

          if [ "$NY_DAY" -le 5 ] && [ "$NY_HHMM" -ge "0930" ] && [ "$NY_HHMM" -lt "1600" ]; then
            echo "US market is open. Dispatching next 15m single-leg stock burst..."
            gh workflow run "$WORKFLOW_FILE" --ref "${{ github.ref_name }}" -f chain_next=true -f test_mode=false
          else
            echo "US market is closed. Ending single-leg stock chain for today."
          fi

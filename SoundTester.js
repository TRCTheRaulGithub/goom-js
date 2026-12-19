export class SoundTester {
  constructor() {
    this.allTimesMax = 32768.0;
    this.volume = 0.0;
    this.accelvar = 0.0;
    this.speedvar = 0.0;
    this.goomLimit = 0.5;
    this.bigGoomLimit = 0.7;
    this.goomPower = 0.0;
    this.provMax = 0.0;
    this.totalGoom = 0;
    this.timeSinceLastGoom = 100;
    this.timeSinceLastBigGoom = 100;
    this.cycle = 0;

    // Parâmetros padrão do Goom
    this.bigGoomSpeedLimit = 10; // / 100 = 0.10
    this.bigGoomFactor = 100;    // / 500 = 0.20
  }

  // Espera Int16Array[512] para canais esquerdo e direito (ou Float32Array convertido * 32767)
  evaluate(leftSamples, rightSamples) {
    let incvar = 0;
    for (let i = 0; i < 512; i += 2) {
      if (incvar < leftSamples[i]) incvar = leftSamples[i];
    }

    if (incvar > this.allTimesMax) this.allTimesMax = incvar;

    this.volume = incvar / this.allTimesMax;
    let difaccel = this.accelvar;
    this.accelvar = this.volume;

    if (this.speedvar > 1.0) this.speedvar = 1.0;

    if (this.speedvar < 0.1) {
      this.accelvar *= (1.0 - this.speedvar);
    } else if (this.speedvar < 0.3) {
      this.accelvar *= (0.9 - (this.speedvar - 0.1) / 2.0);
    } else {
      this.accelvar *= (0.8 - (this.speedvar - 0.3) / 4.0);
    }

    this.accelvar *= 0.95; // ACCEL_MULT
    if (this.accelvar < 0) this.accelvar = 0;

    difaccel = Math.abs(this.accelvar - difaccel);

    const prevspeed = this.speedvar;
    this.speedvar = (this.speedvar + difaccel * 0.5) / 2.0;
    this.speedvar *= 0.99; // SPEED_MULT
    this.speedvar = (this.speedvar + 3.0 * prevspeed) / 4.0;
    this.speedvar = Math.max(0.0, Math.min(1.0, this.speedvar));

    this.timeSinceLastGoom++;
    this.timeSinceLastBigGoom++;
    this.cycle++;

    if (
      this.speedvar > this.bigGoomSpeedLimit / 100.0 &&
      this.accelvar > this.bigGoomLimit &&
      this.timeSinceLastBigGoom > 100
    ) {
      this.timeSinceLastBigGoom = 0;
    }

    if (this.accelvar > this.goomLimit) {
      this.totalGoom++;
      this.timeSinceLastGoom = 0;
      this.goomPower = this.accelvar - this.goomLimit;
    }

    if (this.accelvar > this.provMax) this.provMax = this.accelvar;
    if (this.goomLimit > 1.0) this.goomLimit = 1.0;

    // Ajuste automático a cada ~2 segundos (64 frames)
    if (this.cycle % 64 === 0) {
      if (this.speedvar < 0.01) this.goomLimit *= 0.91;
      if (this.totalGoom > 4) this.goomLimit += 0.02;
      if (this.totalGoom > 7) {
        this.goomLimit *= 1.03;
        this.goomLimit += 0.03;
      }
      if (this.totalGoom > 16) {
        this.goomLimit *= 1.05;
        this.goomLimit += 0.04;
      }
      if (this.totalGoom === 0) this.goomLimit = this.provMax - 0.02;
      if (this.totalGoom === 1 && this.goomLimit > 0.02) this.goomLimit -= 0.01;

      this.totalGoom = 0;
      this.bigGoomLimit = this.goomLimit * (1.0 + this.bigGoomFactor / 500.0);
      this.provMax = 0;
    }
  }
}

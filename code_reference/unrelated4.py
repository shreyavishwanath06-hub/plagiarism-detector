def fibonacci(n):
    a, b = 0, 1
    seq = []
    for _ in range(n):
        seq.append(a)
        a, b = b, a + b
    return seq


def main():
    n = int(input("Enter a positive integer: "))
    print("Fibonacci sequence:", fibonacci(n))


if __name__ == "__main__":
    main()

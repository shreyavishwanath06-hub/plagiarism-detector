def factorial(n):
    result = 1
    for i in range(1, n + 1):
        result *= i
    return result


def main():
    n = int(input("Enter a positive integer: "))
    print("Factorial is", factorial(n))


if __name__ == "__main__":
    main()
